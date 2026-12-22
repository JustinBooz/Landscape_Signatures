#!/usr/bin/env python3
"""Export exact representative memberships in the frozen national reference bank.

The unit is a reference capture's mean raw-coordinate profile, not an
individual photograph or view. Only admitted discovery/check rows enter the
candidate-to-bank-row CSR. Excluded check rows remain visible in the separate
bank metadata. This reads existing profile scores; it does not decode images,
run a visual model, fit geometry, or use a GPU.

Run after CONTROLS_COMPLETE.json, through the project's memory gate. Per-row
shards make interruption resumable; the final receipt binds all source/output
hashes. `load_memberships` provides candidate-ID lookup without a dense matrix.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from national_pattern_engine import geographic_split, digest, file_sha
from national_review_workbench import BANK, MODEL, SOURCES
from national_structure_screen import OUT


SCHEMA = 'national-structure-memberships-v1'
BANK_COLUMNS = ['capture_id', 'capture_e', 'capture_n', 'source_code', 'group_id',
                'n_supported_views', 'support_fraction']
MAX_RSS_KIB = 10 * 1024 * 1024


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return value


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def _write_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as handle:
        np.save(handle, array, allow_pickle=False)
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def _write_npz(path: Path, **arrays) -> None:
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def _assert_memory() -> None:
    # ru_maxrss is KiB on Linux. Refuse an unexpectedly large resident process.
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if used > MAX_RSS_KIB:
        raise MemoryError(f'Membership exporter exceeded 10 GiB peak RSS ({used} KiB)')


def _mask(profile: np.ndarray, condition: dict) -> np.ndarray:
    axis = condition.get('axis')
    pole = condition.get('pole')
    threshold = condition.get('threshold')
    if (isinstance(axis, bool) or not isinstance(axis, int) or
            not 0 <= axis < profile.shape[1] or pole not in ('high', 'low') or
            not isinstance(threshold, (int, float)) or not np.isfinite(threshold)):
        raise ValueError(f'Invalid frozen condition: {condition}')
    values = np.asarray(profile[:, axis], np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite frozen profile coordinate {axis}')
    return values >= threshold if pole == 'high' else values <= threshold


def _joint_rows(profile: np.ndarray, conditions: list[dict], split: np.ndarray) -> np.ndarray:
    if len(conditions) != 2 or conditions[0]['axis'] == conditions[1]['axis']:
        raise ValueError('A representative requires two distinct frozen axes')
    mask = _mask(profile, conditions[0])
    mask &= _mask(profile, conditions[1])
    mask &= split != 2
    return np.flatnonzero(mask).astype(np.int32)


def _features(records: list[dict], dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Canonical pole ID -> one exact frozen threshold across representatives."""
    thresholds = {}
    for record in records:
        for condition in record['conditions']:
            axis, pole, value = condition.get('axis'), condition.get('pole'), condition.get('threshold')
            if (isinstance(axis, bool) or not isinstance(axis, int) or not 0 <= axis < dimension or
                    pole not in ('high', 'low') or isinstance(value, bool) or
                    not isinstance(value, (int, float)) or not np.isfinite(value)):
                raise ValueError(f"{record['id']}: invalid frozen pole")
            feature = 2*axis + int(pole == 'high')
            if feature in thresholds and thresholds[feature] != float(value):
                raise ValueError(f'Feature {feature} has inconsistent frozen thresholds')
            thresholds[feature] = float(value)
    features = np.array(sorted(thresholds), np.int32)
    values = np.array([thresholds[int(feature)] for feature in features], np.float64)
    return features, values


def _packed_bits(profile: np.ndarray, records: list[dict], directory: Path,
                 binding: dict) -> tuple[np.ndarray, dict[int, int], dict]:
    """One row-sequential profile pass, 64-pole batches, persistent packed masks."""
    if sys.byteorder != 'little':
        raise RuntimeError('Packed membership bit order requires a little-endian host')
    n, dimension = profile.shape
    features, thresholds = _features(records, dimension)
    if not len(features):
        raise ValueError('No frozen representative poles')
    blocks = (n + 63)//64
    path = directory/'FROZEN_POLE_BITS.npy'
    receipt_path = directory/'BITS_COMPLETE.json'
    bit_binding = dict(schema=SCHEMA, algorithm='capture-row sequential 64-pole batches; '
        'np.packbits(bitorder=little); frozen inclusive thresholds',
        source_binding_sha256=digest(binding), shape=[int(len(features)), int(blocks)],
        bank_rows=n, feature_ids=features.tolist(), thresholds=thresholds.tolist())
    if path.exists() and receipt_path.exists():
        saved = _read_json(receipt_path)
        if saved.get('binding') != bit_binding or saved.get('bits_sha256') != file_sha(path):
            raise ValueError('Frozen pole bit cache changed')
        bits = np.load(path, mmap_mode='r', allow_pickle=False)
        if bits.shape != (len(features), blocks) or bits.dtype != np.uint64:
            raise ValueError('Frozen pole bit cache shape changed')
        return bits, {int(feature): i for i, feature in enumerate(features)}, saved
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp.npy')
    bits = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint64,
                                    shape=(len(features), blocks))
    axes = features//2
    high = (features % 2) == 1
    # A 4,096-row tile is 34.6 MB. Reusing each tile for all poles avoids
    # thousands of strided full-bank reads and bounds temporary masks to ~1 MB.
    for start in range(0, n, 4096):
        stop = min(start + 4096, n)
        tile = np.asarray(profile[start:stop], np.float32)
        for first in range(0, len(features), 64):
            last = min(first + 64, len(features))
            values = np.asarray(tile[:, axes[first:last]], np.float64)
            threshold = thresholds[None, first:last]
            mask = np.where(high[None, first:last], values >= threshold, values <= threshold).T
            pad = (-mask.shape[1]) % 64
            if pad:
                mask = np.pad(mask, ((0, 0), (0, pad)), constant_values=False)
            packed = np.packbits(mask, axis=1, bitorder='little').view(np.uint64)
            bits[first:last, start//64:(start + mask.shape[1])//64] = packed
        if start and start % (4096*8) == 0:
            _assert_memory()
    bits.flush(); del bits
    with temporary.open('rb') as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)
    saved = dict(schema=SCHEMA, binding=bit_binding, bits_sha256=file_sha(path),
                 bytes=path.stat().st_size)
    _write_json(receipt_path, saved)
    return (np.load(path, mmap_mode='r', allow_pickle=False),
            {int(feature): i for i, feature in enumerate(features)}, saved)


def _joint_rows_packed(bits: np.ndarray, lookup: dict[int, int],
                       conditions: list[dict], split: np.ndarray) -> np.ndarray:
    if len(conditions) != 2 or conditions[0]['axis'] == conditions[1]['axis']:
        raise ValueError('A representative requires two distinct frozen axes')
    features = [2*c['axis'] + int(c['pole'] == 'high') for c in conditions]
    both = np.bitwise_and(bits[lookup[features[0]]], bits[lookup[features[1]]])
    mask = np.unpackbits(np.ascontiguousarray(both).view(np.uint8),
                         bitorder='little')[:len(split)].astype(bool)
    mask &= split != 2
    return np.flatnonzero(mask).astype(np.int32)


def _check_rows(rows: np.ndarray, split: np.ndarray, discovery_count: int,
                check_count: int, *, candidate_id: str) -> None:
    if rows.dtype != np.int32 or rows.ndim != 1 or (len(rows) and
            (rows[0] < 0 or rows[-1] >= len(split) or np.any(np.diff(rows) <= 0))):
        raise ValueError(f'{candidate_id}: membership rows are not sorted unique bank indices')
    observed = np.bincount(split[rows], minlength=3)
    if (int(observed[0]) != discovery_count or int(observed[1]) != check_count or
            int(observed[2]) != 0 or len(rows) != discovery_count + check_count):
        raise ValueError(f'{candidate_id}: memberships differ from frozen controls counts')


def _bank(prepared: dict, nominations: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    if (not prepared.get('complete') or prepared.get('model') != MODEL or
            prepared.get('reference_count') != 262144):
        raise ValueError('Wrong or incomplete frozen reference bank')
    binding = nominations['binding']['model']
    if (binding.get('reference_sha256') != prepared['artifacts']['reference']['sha256'] or
            binding.get('profiles_sha256') != prepared['artifacts']['profiles']['sha256'] or
            binding.get('reference_count') != prepared['reference_count']):
        raise ValueError('Nominations refer to a different reference bank')
    for name, filename in [('reference', 'reference.parquet'), ('profiles', 'profiles.npy')]:
        if Path(prepared['artifacts'][name]['path']).resolve() != (BANK/filename).resolve():
            raise ValueError(f'Frozen {name} artifact has an unexpected path')
    for name in ('reference', 'profiles'):
        item = prepared['artifacts'][name]
        stat = Path(item['path']).stat()
        if stat.st_size != item['bytes'] or stat.st_mtime_ns != item['mtime_ns']:
            raise ValueError(f'Frozen {name} input changed')
    reference = pd.read_parquet(BANK/'reference.parquet', columns=BANK_COLUMNS)
    profiles = np.load(BANK/'profiles.npy', mmap_mode='r', allow_pickle=False)
    if (len(reference) != prepared['reference_count'] or
            profiles.shape != (len(reference), 2112) or profiles.dtype != np.float32):
        raise ValueError('Frozen metadata/profile alignment changed')
    ids = reference.capture_id.to_numpy(np.int64)
    if np.any(np.diff(ids) <= 0):
        raise ValueError('Reference capture IDs must be strictly increasing')
    split, _, _, info = geographic_split(reference.capture_e.to_numpy(),
                                         reference.capture_n.to_numpy(),
                                         reference.group_id.to_numpy(np.int64))
    if info != nominations['binding']['split']:
        raise ValueError('Geographic/acquisition split differs from frozen nominations')
    if not np.isin(split, [0, 1, 2]).all():
        raise ValueError('Unknown reference split value')
    reference.insert(0, 'bank_row', np.arange(len(reference), dtype=np.int32))
    reference.insert(2, 'split', split)
    reference['source_name'] = [SOURCES[int(code)] for code in reference.source_code]
    reference['source_family'] = [
        'mapillary' if name.startswith('mapillary') else name for name in reference.source_name]
    return reference, profiles, split, info


def _candidate_receipts(out: Path, nominations: dict, controls: dict):
    """Preflight every completed record before writing any membership shard."""
    records = []
    hasher = hashlib.sha256()
    expected_binding = controls['binding']
    for k in nominations['representatives']:
        candidate_id = f'P{k:04d}'
        path = out/'candidates'/f'{k:04d}.json'
        if not path.is_file():
            raise FileNotFoundError(f'Missing completed controls record: {path}')
        checksum = file_sha(path)
        raw = _read_json(path)
        pair = nominations['pairs'][k]
        if (raw.get('id') != candidate_id or raw.get('nomination_index') != k or
                raw.get('binding') != expected_binding or
                raw.get('conditions') != pair['conditions']):
            raise ValueError(f'{candidate_id}: controls identity or frozen conditions changed')
        d, c = raw['discovery']['joint_count'], raw['check']['joint_count']
        if (isinstance(d, bool) or isinstance(c, bool) or not isinstance(d, int) or
                not isinstance(c, int) or d < 0 or c < 0 or d != pair['discovery_count']):
            raise ValueError(f'{candidate_id}: invalid controls counts')
        records.append(dict(id=candidate_id, nomination_index=k, conditions=pair['conditions'],
                            discovery_count=d, check_count=c, candidate_sha256=checksum))
        hasher.update(f'{candidate_id}\t{checksum}\n'.encode())
    return records, hasher.hexdigest()


def _shard(directory: Path, record: dict, bits: np.ndarray, lookup: dict[int, int],
           split: np.ndarray, binding_hash: str) -> np.ndarray:
    shards = directory/'shards'
    shards.mkdir(parents=True, exist_ok=True)
    path = shards/f"{record['id']}.npy"
    receipt_path = shards/f"{record['id']}.json"
    expected = dict(schema=SCHEMA, binding_hash=binding_hash,
                    candidate_id=record['id'], candidate_sha256=record['candidate_sha256'],
                    discovery_count=record['discovery_count'], check_count=record['check_count'])
    if path.exists() and receipt_path.exists():
        saved = _read_json(receipt_path)
        if not all(saved.get(k) == v for k, v in expected.items()):
            raise ValueError(f"{record['id']}: cached shard binding changed")
        if saved.get('rows_sha256') != file_sha(path):
            raise ValueError(f"{record['id']}: cached shard bytes changed")
        rows = np.load(path, mmap_mode='r', allow_pickle=False)
        _check_rows(rows, split, record['discovery_count'], record['check_count'],
                    candidate_id=record['id'])
        return rows
    rows = _joint_rows_packed(bits, lookup, record['conditions'], split)
    _check_rows(rows, split, record['discovery_count'], record['check_count'],
                candidate_id=record['id'])
    _write_npy(path, rows)
    _write_json(receipt_path, dict(expected, rows_sha256=file_sha(path), member_count=len(rows)))
    return rows


@dataclass
class MembershipIndex:
    """Sparse candidate -> bank-row lookup for downstream human-study consumers."""

    candidate_ids: tuple[str, ...]
    indptr: np.ndarray
    indices: np.ndarray
    bank: pd.DataFrame
    receipt: dict

    @cached_property
    def _lookup(self) -> dict[str, int]:
        return {cid: i for i, cid in enumerate(self.candidate_ids)}

    def member_rows(self, candidate_id: str, split: int | None = None) -> np.ndarray:
        i = self._lookup[candidate_id]
        rows = self.indices[self.indptr[i]:self.indptr[i+1]]
        if split is None:
            return rows
        if split not in (0, 1):
            raise ValueError('Membership split must be 0=discovery or 1=check')
        return rows[self.bank.split.to_numpy()[rows] == split]

    def member_capture_ids(self, candidate_id: str, split: int | None = None) -> np.ndarray:
        return self.bank.capture_id.to_numpy()[self.member_rows(candidate_id, split)]

    def member_metadata(self, candidate_id: str, split: int | None = None) -> pd.DataFrame:
        return self.bank.iloc[self.member_rows(candidate_id, split)].copy()


def load_memberships(receipt_path: str | Path) -> MembershipIndex:
    """Verify output hashes once, then permit O(member count) candidate lookup."""
    receipt = _read_json(Path(receipt_path))
    if receipt.get('schema') != SCHEMA or not receipt.get('complete'):
        raise ValueError('Membership export is not complete')
    paths = {name: Path(item['path']) for name, item in receipt['artifacts'].items()}
    for name, path in paths.items():
        if file_sha(path) != receipt['artifacts'][name]['sha256']:
            raise ValueError(f'Membership artifact changed: {name}')
    representatives = _read_json(paths['representatives'])
    with np.load(paths['csr'], allow_pickle=False) as data:
        indptr = data['indptr'].astype(np.int64, copy=False)
        indices = data['indices'].astype(np.int32, copy=False)
        shape = tuple(int(v) for v in data['shape'])
    bank = pd.read_parquet(paths['bank_metadata'])
    candidate_ids = tuple(item['id'] for item in representatives['representatives'])
    if (shape != (len(candidate_ids), len(bank)) or len(indptr) != len(candidate_ids)+1 or
            indptr[0] != 0 or indptr[-1] != len(indices) or np.any(np.diff(indptr) < 0) or
            np.any(indices < 0) or np.any(indices >= len(bank)) or
            not np.array_equal(bank.bank_row.to_numpy(), np.arange(len(bank)))):
        raise ValueError('Membership CSR or bank metadata is inconsistent')
    return MembershipIndex(candidate_ids, indptr, indices, bank, receipt)


def run(out: str | Path = OUT) -> Path:
    started = time.monotonic()
    out = Path(out).expanduser().resolve()
    controls_path, nominations_path = out/'CONTROLS_COMPLETE.json', out/'NOMINATIONS.json'
    if not controls_path.exists():
        raise FileNotFoundError('Controls must finish before exporting memberships')
    controls, nominations = _read_json(controls_path), _read_json(nominations_path)
    if (not controls.get('complete') or not nominations.get('frozen_before_check') or
            controls.get('representatives') != len(nominations['representatives'])):
        raise ValueError('Controls/nominations are incomplete or inconsistent')
    frozen = dict(nominations)
    expected_definition_hash = frozen.pop('definition_sha256', None)
    if expected_definition_hash != digest(frozen):
        raise ValueError('Nominations definition checksum changed')
    nominations_sha = file_sha(nominations_path)
    if controls['binding'].get('nominations_sha256') != nominations_sha:
        raise ValueError('Controls refer to different nominations')
    prepared_path = BANK/'PREPARED.json'
    prepared = _read_json(prepared_path)
    records, candidate_set_sha = _candidate_receipts(out, nominations, controls)
    binding = dict(schema=SCHEMA, producer_sha256=file_sha(Path(__file__)),
        nominations_sha256=nominations_sha, controls_sha256=file_sha(controls_path),
        candidate_set_sha256=candidate_set_sha, prepared_sha256=file_sha(prepared_path),
        reference_sha256=prepared['artifacts']['reference']['sha256'],
        profiles_sha256=prepared['artifacts']['profiles']['sha256'],
        split_definition=nominations['binding']['split'])
    key = digest(binding)[:24]
    directory = out/'memberships'/key
    directory.mkdir(parents=True, exist_ok=True)
    final_path = out/'MEMBERSHIPS_COMPLETE.json'
    if final_path.exists():
        old = _read_json(final_path)
        if old.get('binding') == binding:
            load_memberships(final_path)
            return final_path
    reference, profile, split, split_info = _bank(prepared, nominations)
    _assert_memory()
    bits, lookup, bit_receipt = _packed_bits(profile, records, directory, binding)
    # The packed bit orientation and inclusive threshold rule are checked
    # against direct score comparisons on ten deterministic representatives.
    test_positions = np.unique(np.linspace(0, len(records)-1, min(10, len(records)),
                                           dtype=np.int64))
    direct_checks = []
    for pos in test_positions:
        record = records[int(pos)]
        direct = _joint_rows(profile, record['conditions'], split)
        packed = _joint_rows_packed(bits, lookup, record['conditions'], split)
        if not np.array_equal(direct, packed):
            raise ValueError(f"{record['id']}: packed pole masks differ from direct scores")
        _check_rows(packed, split, record['discovery_count'], record['check_count'],
                    candidate_id=record['id'])
        direct_checks.append(record['id'])
    lengths = []
    for pos, record in enumerate(records):
        rows = _shard(directory, record, bits, lookup, split, key)
        lengths.append(len(rows))
        if (pos + 1) % 100 == 0:
            _assert_memory()
            print(f'memberships {pos + 1}/{len(records)}', flush=True)
    indptr = np.empty(len(records)+1, np.int64)
    indptr[0] = 0; np.cumsum(np.asarray(lengths, np.int64), out=indptr[1:])
    indices = np.empty(int(indptr[-1]), np.int32)
    representatives = []
    for pos, record in enumerate(records):
        rows = np.load(directory/'shards'/f"{record['id']}.npy", mmap_mode='r', allow_pickle=False)
        indices[indptr[pos]:indptr[pos+1]] = rows
        representatives.append(dict(id=record['id'], nomination_index=record['nomination_index'],
            conditions=record['conditions'], discovery_count=record['discovery_count'],
            check_count=record['check_count'], member_start=int(indptr[pos]),
            member_stop=int(indptr[pos+1]), candidate_sha256=record['candidate_sha256']))
    csr_path = directory/'MEMBERSHIPS_CSR.npz'
    _write_npz(csr_path, indptr=indptr, indices=indices,
               shape=np.array([len(records), len(reference)], np.int64))
    metadata_path = directory/'BANK_METADATA.parquet'
    temporary = metadata_path.with_name(metadata_path.name + f'.{os.getpid()}.tmp')
    reference.to_parquet(temporary, index=False)
    temporary.replace(metadata_path)
    representatives_path = directory/'REPRESENTATIVES.json'
    _write_json(representatives_path, dict(schema=SCHEMA,
        unit='frozen reference capture mean raw profile', representatives=representatives))
    artifacts = {name: dict(path=str(path), sha256=file_sha(path), bytes=path.stat().st_size)
                 for name, path in [('csr', csr_path), ('bank_metadata', metadata_path),
                                    ('representatives', representatives_path),
                                    ('frozen_pole_bits', directory/'FROZEN_POLE_BITS.npy')]}
    receipt = dict(schema=SCHEMA, complete=True, binding=binding, artifacts=artifacts,
        representative_count=len(records), bank_rows=len(reference),
        discovery_rows=int((split == 0).sum()), check_rows=int((split == 1).sum()),
        excluded_check_rows=int((split == 2).sum()), membership_entries=len(indices),
        unit='capture mean of frozen 2,112-dimensional raw scores, thresholded at frozen 10% pole cutoffs; not an individual view',
        membership_rule='exact inclusive pole thresholds; two-axis conjunction; discovery/check admitted rows only',
        packed_mask_validation=dict(direct_score_representatives=direct_checks,
                                    bit_cache_sha256=bit_receipt['bits_sha256'],
                                    all_candidate_counts_verified=True),
        metadata_crs='EPSG:2056', source_names=SOURCES, split=split_info,
        seconds=time.monotonic()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    _assert_memory()
    _write_json(directory/'MEMBERSHIPS_COMPLETE.json', receipt)
    _write_json(final_path, receipt)
    print(json.dumps({k: receipt[k] for k in ('representative_count', 'bank_rows',
        'membership_entries', 'seconds', 'peak_rss_kib')}), flush=True)
    return final_path


def _self_test() -> None:
    x = np.array([[2, 2], [2, -2], [-2, 2], [-2, -2], [1, 1]], np.float32)
    split = np.array([0, 1, 1, 2, 0], np.uint8)
    conditions = [dict(axis=0, pole='high', threshold=1.),
                  dict(axis=1, pole='high', threshold=1.)]
    rows = _joint_rows(x, conditions, split)
    np.testing.assert_array_equal(rows, [0, 4])
    _check_rows(rows, split, 2, 0, candidate_id='known-answer')
    try:
        _check_rows(rows, split, 1, 1, candidate_id='known-answer')
    except ValueError:
        pass
    else:
        raise AssertionError('Count mismatch was accepted')
    bank = pd.DataFrame(dict(bank_row=np.arange(5), capture_id=np.arange(100, 105), split=split))
    lookup = MembershipIndex(('P0000',), np.array([0, 2]), rows, bank, {})
    np.testing.assert_array_equal(lookup.member_capture_ids('P0000'), [100, 104])
    np.testing.assert_array_equal(lookup.member_rows('P0000', split=0), [0, 4])
    np.testing.assert_array_equal(lookup.member_rows('P0000', split=1), [])
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        records = [dict(id='P0000', conditions=conditions)]
        bits, feature_lookup, _ = _packed_bits(x, records, Path(temporary), dict(test='small'))
        packed_rows = _joint_rows_packed(bits, feature_lookup, conditions, split)
        np.testing.assert_array_equal(packed_rows, rows)
    print('membership self-test passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        _self_test() if args.self_test else run(args.out)
