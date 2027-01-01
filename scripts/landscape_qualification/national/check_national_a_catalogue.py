"""Independent fixed-16 catalogue smoke parity and accepted-shard rewrite check.

This reads only the selected audit parts and compact smoke shards. It never opens
the national vector arrays or reference indexes. Use snapshot after the first
smoke run, rerun the writer, then verify with the same snapshot path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231')
CHANNELS = ('local', 'context500')
FAMILIES = ('google', 'mapillary', 'apple')
MAX_AUDIT_BYTES = 24 << 20
MAX_SMOKE_BYTES = 24 << 20
TOLERANCE = 1e-10


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def selection_and_scope(root: Path) -> tuple[list[int], Path, int]:
    tile = root / 'tiled_20261231'
    selection = read_json(tile / 'parallel_benchmark_selection.json')
    ids = [int(x) for x in selection['selected_ids']]
    check(len(ids) == 16 and len(set(ids)) == 16, 'Smoke selection is not 16 unique IDs')
    check(selection['expected_searches'] == 96, 'Smoke search count is not 96')
    scope = root / 'catalogue_20270101' / 'smoke' / selection['selected_ids_sha256'][:16]
    bound = read_json(scope / 'scope.json')
    check(bound['schema'] == 'national_a_catalogue_scope/1', 'Unexpected smoke scope schema')
    check(bound['mode'] == 'smoke', 'Scope is not smoke')
    check(bound['query_count'] == 16, 'Scope query count differs')
    check(bound['query_ids_sha256'] == selection['selected_ids_sha256'], 'Scope selected IDs differ')
    check(bound['selection_sha256'] == sha(tile / 'parallel_benchmark_selection.json'), 'Scope selection file changed')
    return ids, scope, int(bound['query_chunk_size'])


def collect(root: Path) -> tuple[list[int], Path, list[dict], dict[str, object]]:
    ids, scope, chunk_size = selection_and_scope(root)
    check(1 <= chunk_size <= 128, 'Invalid chunk size')
    n_chunks = math.ceil(len(ids) / chunk_size)
    scope_sha = sha(scope / 'scope.json')
    rows: list[dict] = []
    files: dict[str, object] = {}
    total_bytes = 0
    for i in range(n_chunks):
        payload = scope / 'shards' / f'chunk_{i:06d}.npz'
        receipt = scope / 'shards' / f'chunk_{i:06d}.json'
        check(payload.is_file() and receipt.is_file(), f'Missing accepted shard {i}')
        total_bytes += payload.stat().st_size + receipt.stat().st_size
        check(total_bytes <= MAX_SMOKE_BYTES, 'Smoke shard read allowance exceeded')
        marker = read_json(receipt)
        start, stop = i * chunk_size, min((i + 1) * chunk_size, 16)
        check(marker['schema'] == 'national_a_catalogue_shard/1', f'Shard {i} schema differs')
        check((marker['index'], marker['start'], marker['stop'], marker['rows']) ==
              (i, start, stop, stop-start), f'Shard {i} range differs')
        check(marker['scope_sha256'] == scope_sha, f'Shard {i} scope differs')
        check(marker['payload_sha256'] == sha(payload), f'Shard {i} checksum differs')
        with np.load(payload, allow_pickle=False) as arrays:
            check(np.array_equal(arrays['query_id'], np.asarray(ids[start:stop], np.int64)),
                  f'Shard {i} query IDs or order differ')
            check(arrays['channel_available'].shape == (stop-start, 2), f'Shard {i} availability shape')
            for key in ('raw_id', 'raw_l2', 'diverse_id', 'diverse_l2'):
                check(arrays[key].shape == (stop-start, 2, 3, 8), f'Shard {i} {key} shape')
            for key in ('raw_count', 'diverse_count', 'raw_shortfall', 'diverse_shortfall'):
                check(arrays[key].shape == (stop-start, 2, 3), f'Shard {i} {key} shape')
            check(arrays['raw_id'].dtype == np.int64 and arrays['diverse_id'].dtype == np.int64,
                  f'Shard {i} ID precision differs')
            check(arrays['raw_l2'].dtype == np.float64 and arrays['diverse_l2'].dtype == np.float64,
                  f'Shard {i} distance precision differs')
            for j in range(stop-start):
                rows.append({key: arrays[key][j].copy() for key in arrays.files})
        for path in (payload, receipt):
            stat = path.stat()
            files[str(path)] = {'sha256': sha(path), 'inode': stat.st_ino,
                                'mtime_ns': stat.st_mtime_ns, 'size': stat.st_size}
    check(len(rows) == 16, 'Smoke row coverage differs')
    return ids, scope, rows, files


def compare_audits(root: Path, ids: list[int], rows: list[dict]) -> dict:
    audit_root = root / 'tiled_20261231' / 'audit_parts' / 'fresh'
    audit_bytes = 0
    compared = 0
    max_error = 0.0
    for q, row in zip(ids, rows, strict=True):
        check(row['channel_available'].tolist() == [True, True], f'Fresh smoke query {q} lacks context')
        for c, channel in enumerate(CHANNELS):
            for f, family in enumerate(FAMILIES):
                path = audit_root / f'{channel}_{q}_{family}.json'
                check(path.is_file(), f'Missing saved audit part: {path.name}')
                audit_bytes += path.stat().st_size
                check(audit_bytes <= MAX_AUDIT_BYTES, 'Saved audit read allowance exceeded')
                part = read_json(path)
                record = part['record']
                check(part['schema'] == 'national_a_tiled_audit_part/1', f'Audit schema differs: {path.name}')
                check(record['panel'] == 'fresh' and int(record['query_id']) == q and
                      record['channel'] == channel and record['target_family'].lower() == family,
                      f'Audit row identity differs: {path.name}')
                for label, id_key, l2_key in (('raw', 'approx_raw_ids', 'approx_raw_l2'),
                                              ('diverse', 'approx_diversity_ids', 'approx_diversity_l2')):
                    expected_ids = [int(v) for v in record[id_key]]
                    expected_l2 = np.asarray(record[l2_key], np.float64)
                    count = int(row[f'{label}_count'][c, f])
                    observed_ids = row[f'{label}_id'][c, f]
                    observed_l2 = row[f'{label}_l2'][c, f]
                    check(count == len(expected_ids), f'{path.name} {label} count differs')
                    check(int(row[f'{label}_shortfall'][c, f]) == 8-count,
                          f'{path.name} {label} shortfall differs')
                    check(observed_ids[:count].tolist() == expected_ids,
                          f'{path.name} {label} ordered IDs differ')
                    check(np.all(observed_ids[count:] == -1) and np.isnan(observed_l2[count:]).all(),
                          f'{path.name} {label} padding differs')
                    error = float(np.max(np.abs(observed_l2[:count]-expected_l2))) if count else 0.0
                    check(math.isfinite(error) and error <= TOLERANCE,
                          f'{path.name} {label} L2 error {error} exceeds {TOLERANCE}')
                    max_error = max(max_error, error)
                compared += 1
    check(compared == 96, 'Did not compare exactly 96 saved audit searches')
    return {'comparisons': compared, 'max_l2_error': max_error, 'audit_bytes_read': audit_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('snapshot', 'verify'))
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args()
    ids, scope, rows, files = collect(args.root)
    parity = compare_audits(args.root, ids, rows)
    result = {'schema': 'independent_catalogue_smoke_check/1', 'scope': str(scope),
              'selection_ids': ids, 'parity': parity, 'accepted_shard_files': files}
    if args.stage == 'snapshot':
        check(not args.snapshot.exists(), 'Snapshot already exists; refusing overwrite')
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print(json.dumps({'stage': 'snapshot', 'parity': parity, 'files': len(files)}, sort_keys=True))
    else:
        before = read_json(args.snapshot)
        check(before['schema'] == result['schema'] and before['selection_ids'] == ids,
              'Before/after smoke selection differs')
        check(before['accepted_shard_files'] == files, 'Accepted smoke shard rewritten on resume')
        print(json.dumps({'stage': 'verify', 'parity': parity, 'files_unchanged': len(files)}, sort_keys=True))


if __name__ == '__main__':
    main()
