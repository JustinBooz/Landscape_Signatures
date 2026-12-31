"""Capture-equal descriptive contexts on the frozen national Package A bank.

These density-dependent observed-panorama fields are descriptive only and are
not split-safe validation evidence. No source score shard is opened here.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time

import numpy as np

try:
    from . import national_a_materialize as parent
    from .package_a_contexts import PackageAContexts, ROOT
    from .package_a_prepare import _process_io
except ImportError:
    import national_a_materialize as parent
    from package_a_contexts import PackageAContexts, ROOT
    from package_a_prepare import _process_io

HERE = Path(__file__).resolve()
A = ROOT / 'package_a_national_20261231'
OUT = A / 'descriptive_20261231'
RADII = (100, 250, 500, 1000)
AXES = 2112
TARGET = 1_298_354
_WORK = {}


def _hash_bytes(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def _identity(path):
    s = Path(path).stat()
    return {'device': s.st_dev, 'inode': s.st_ino, 'bytes': s.st_size}


def _freeze(root):
    a = Path(root) / 'package_a_national_20261231'
    p = a / 'descriptive_protocol_freeze.json'
    d = json.loads(p.read_text())
    expected = {'schema': 'national_a_descriptive_protocol_freeze/1',
                'status': 'frozen_before_descriptive_fields', 'anchor_count': TARGET,
                'radii_m': list(RADII), 'axes': AXES,
                'donor_membership': 'all_safe_complete_four_exclude_self_identity',
                'weighting': 'capture_equal', 'donor_tracks': [0, 1, 2],
                'include_same_group': True, 'minimum_donors': 1,
                'source_precision': 'float32', 'stored_mean_precision': 'float64',
                'descriptive_only': True, 'split_safe_for_validation': False}
    if any(d.get(k) != v for k, v in expected.items()) or \
            parent.sha(d['protocol_path']) != d['protocol_sha256'] or \
            Path(d['output_root']) != a / 'descriptive_20261231':
        raise ValueError('Descriptive protocol freeze differs')
    return d, parent.sha(p)


def _parent(root):
    a = Path(root) / 'package_a_national_20261231'; materialized = a / 'materialized'
    freeze, freeze_sha = _freeze(root)
    binding_path, receipt_path = materialized / 'binding.json', materialized / 'bank_receipt.json'
    if parent.sha(binding_path) != freeze['materialized_binding_sha256'] or \
            parent.sha(receipt_path) != freeze['bank_receipt_sha256']:
        raise ValueError('Original materialized binding or bank receipt differs from freeze')
    binding, receipt = json.loads(binding_path.read_text()), json.loads(receipt_path.read_text())
    if receipt.get('status') != 'complete' or receipt.get('binding_sha256') != parent.sha(binding_path) or \
            receipt.get('rows') != binding.get('bank_rows') or \
            receipt.get('axes') != AXES or receipt.get('dtype') != 'float32' or \
            _identity(materialized / 'bank.npy') != receipt.get('bank_identity'):
        raise ValueError('Original bank incomplete or changed physical identity')
    return materialized, binding, receipt, freeze_sha


def donor_mask(c):
    """All safe complete-four observed captures, including non-fit tracks 1/2."""
    track = c.catalog['capture_track']
    safe = c.donor_eligible | np.isin(track, (1, 2))
    return (safe & c.catalog['score_access'] & c.catalog['complete_four_supported'] &
            np.isin(track, (0, 1, 2)) & ~c.identity_has_protected_test &
            ~c.group_has_protected_test)


class DescriptiveContexts(PackageAContexts):
    def __init__(self, root=ROOT):
        super().__init__(root, modes=('public',))
        self.donor_eligible = donor_mask(self)


def _binding(root, chunk_size, c, materialized, original, bank, freeze_sha):
    ids = np.load(materialized / 'bank_ids.npy', mmap_mode='r', allow_pickle=False)
    anchors = np.load(materialized / 'anchors.npy', mmap_mode='r', allow_pickle=False)
    selected = c.ids[c.donor_eligible]
    if len(selected) != len(ids) or not np.array_equal(selected, ids) or \
            _hash_bytes(ids) != original['bank_ids_sha256'] or \
            len(anchors) != TARGET or _hash_bytes(anchors) != original['anchor_ids_sha256']:
        raise ValueError('Descriptive donor or anchor roster differs from source bank')
    if c.binding != original['catalog_binding'] or chunk_size < 1:
        raise ValueError('Catalog or chunk size differs')
    return {'schema': 'national_a_descriptive_binding/1',
            'protocol_freeze_sha256': freeze_sha,
            'materialized_binding_sha256': parent.sha(materialized / 'binding.json'),
            'bank_receipt_sha256': parent.sha(materialized / 'bank_receipt.json'),
            'bank_identity': bank['bank_identity'], 'catalog_binding': c.binding,
            'anchor_ids_sha256': original['anchor_ids_sha256'],
            'bank_ids_sha256': original['bank_ids_sha256'],
            'anchor_count': TARGET, 'bank_rows': len(ids), 'axes': AXES,
            'radii_m': list(RADII), 'chunk_size': int(chunk_size),
            'source_code_sha256': parent.sha(HERE),
            'donor_membership': 'all_safe_complete_four_exclude_self_identity',
            'weighting': 'capture_equal', 'minimum_donors': 1,
            'include_same_group': True, 'allowed_donor_tracks': [0, 1, 2],
            'descriptive_only': True, 'split_safe_for_validation': False}


def prepare(root=ROOT, out=OUT, chunk_size=512):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        materialized, original, bank, freeze_sha = _parent(root)
        c = DescriptiveContexts(root)
        binding = _binding(root, chunk_size, c, materialized, original, bank, freeze_sha)
        p = out / 'binding.json'
        if p.exists():
            if json.loads(p.read_text()) != binding:
                raise ValueError('Descriptive binding changed')
        else:
            parent.save_json(p, binding)
        return binding


def _bound(root, out):
    root, out = Path(root), Path(out)
    materialized, original, bank, freeze_sha = _parent(root)
    b = json.loads((out / 'binding.json').read_text())
    if b.get('protocol_freeze_sha256') != freeze_sha or \
            b.get('materialized_binding_sha256') != parent.sha(materialized / 'binding.json') or \
            b.get('bank_receipt_sha256') != parent.sha(materialized / 'bank_receipt.json') or \
            b.get('bank_identity') != bank['bank_identity'] or \
            b.get('source_code_sha256') != parent.sha(HERE) or \
            b.get('descriptive_only') is not True or \
            b.get('split_safe_for_validation') is not False:
        raise ValueError('Descriptive source or binding changed')
    return b, materialized


def _moments(bank, positions):
    n = len(positions)
    mean = np.zeros(AXES, np.float64)
    for start in range(0, n, 256):
        x = np.asarray(bank[positions[start:start + 256]], dtype=np.float64)
        mean += x.sum(axis=0, dtype=np.float64)
    mean /= n
    trace = 0.0
    for start in range(0, n, 256):
        x = np.asarray(bank[positions[start:start + 256]], dtype=np.float64)
        delta = x - mean
        trace += float(np.einsum('ij,ij->', delta, delta, optimize=False))
    return mean, trace / n


def _one(c, bank_ids, bank, capture_id):
    route = c.route(int(capture_id), radii=RADII, mode='public',
                    complete_four_only=True, exclude_same_group=False)
    row = route['catalog_row']; cat = c.catalog
    dr = route['donor_catalog_rows']; did = route['donor_capture_ids']
    dist = route['donor_distance_m']
    if len(did) != len(np.unique(did)) or np.any(did == capture_id) or \
            np.any(c.identity_representative[dr] == c.identity_representative[row]) or \
            np.any(~c.donor_eligible[dr]):
        raise ValueError('Route violates unique safe identity membership')
    out = {'capture_id': int(capture_id), 'capture_e': float(cat['capture_e'][row]),
           'capture_n': float(cat['capture_n'][row]), 'group_id': int(cat['group_id'][row]),
           'source_code': int(cat['source_code'][row]), 'capture_track': int(cat['capture_track'][row]),
           'year': int(cat['year'][row]), 'season': int(cat['season'][row]),
           'source_offset_m': float(route['source_offset_m']),
           'mean': np.full((4, AXES), np.nan, np.float64),
           'trace_variance': np.full(4, np.nan, np.float64),
           'donor_count': np.zeros(4, np.int32), 'group_count': np.zeros(4, np.int32),
           'own_group_count': np.zeros(4, np.int32),
           'own_group_fraction': np.full(4, np.nan, np.float64),
           'own_group_only': np.zeros(4, bool),
           'zero_distance_count': np.zeros(4, np.int32),
           'nearest_distance_m': np.full(4, np.nan, np.float64),
           'farthest_distance_m': np.full(4, np.nan, np.float64),
           'available': np.zeros(4, bool), 'singleton': np.zeros(4, bool),
           'ess': np.full(4, np.nan, np.float64),
           'source_counts': np.zeros((4, 4), np.int32),
           'track_counts': np.zeros((4, 4), np.int32),
           'source_weight_mass': np.full((4, 4), np.nan, np.float64),
           'track_weight_mass': np.full((4, 4), np.nan, np.float64),
           'max_group_weight_mass': np.full(4, np.nan, np.float64),
           'group_mass_hhi': np.full(4, np.nan, np.float64)}
    for j, radius in enumerate(RADII):
        use = dist <= radius
        rows, ids, ds = dr[use], did[use], dist[use]
        n = len(rows); out['donor_count'][j] = n
        if not n:
            continue
        groups = cat['group_id'][rows]; source = cat['source_code'][rows]; track = cat['capture_track'][rows]
        if np.any(~np.isin(source, (0, 1, 2, 3))) or np.any(~np.isin(track, (0, 1, 2))):
            raise ValueError('Unknown source or forbidden donor track')
        _, gc = np.unique(groups, return_counts=True)
        own = int(np.count_nonzero(groups == cat['group_id'][row]))
        out['group_count'][j] = len(gc); out['own_group_count'][j] = own
        out['own_group_fraction'][j] = own / n; out['own_group_only'][j] = own == n
        out['zero_distance_count'][j] = int(np.count_nonzero(ds == 0))
        out['nearest_distance_m'][j] = float(np.min(ds)); out['farthest_distance_m'][j] = float(np.max(ds))
        out['available'][j] = True; out['singleton'][j] = n == 1; out['ess'][j] = float(n)
        out['source_counts'][j] = np.bincount(source, minlength=4)[:4]
        out['track_counts'][j] = np.bincount(track, minlength=4)[:4]
        out['source_weight_mass'][j] = out['source_counts'][j] / n
        out['track_weight_mass'][j] = out['track_counts'][j] / n
        out['max_group_weight_mass'][j] = float(np.max(gc)) / n
        out['group_mass_hhi'][j] = float(np.square(gc.astype(np.float64) / n).sum())
        pos = np.searchsorted(bank_ids, ids)
        if np.any(pos >= len(bank_ids)) or not np.array_equal(bank_ids[pos], ids):
            raise ValueError('Routed donor absent from approved float32 source bank')
        out['mean'][j], out['trace_variance'][j] = _moments(bank, pos)
    return out


def _init_worker(root, out):
    global _WORK
    b, materialized = _bound(root, out)
    c = DescriptiveContexts(root)
    ids = np.load(materialized / 'bank_ids.npy', mmap_mode='r', allow_pickle=False)
    anchors = np.load(materialized / 'anchors.npy', mmap_mode='r', allow_pickle=False)
    if c.binding != b['catalog_binding'] or _hash_bytes(ids) != b['bank_ids_sha256'] or \
            _hash_bytes(anchors) != b['anchor_ids_sha256'] or \
            not np.array_equal(c.ids[c.donor_eligible], ids):
        raise ValueError('Descriptive catalog or roster changed')
    _ = c.graph
    _WORK = {'c': c, 'bank_ids': ids, 'anchors': anchors,
             'bank': np.load(materialized / 'bank.npy', mmap_mode='r', allow_pickle=False),
             'out': Path(out), 'binding': b}


def _child_init():
    if not _WORK:
        raise RuntimeError('Fork worker did not inherit catalog, graph and bank')


def _mean_slices_match(out, start, stop, hashes):
    if not isinstance(hashes, dict) or set(hashes) != {str(r) for r in RADII}:
        return False
    for radius in RADII:
        arr = np.load(Path(out) / f'means_{radius}.npy', mmap_mode='r', allow_pickle=False)
        if hashlib.sha256(np.asarray(arr[start:stop]).tobytes()).hexdigest() != hashes[str(radius)]:
            return False
    return True


def _chunk(task):
    index, start, stop, fixture_ids, fixture_file_sha = task
    w = _WORK; out = w['out']; b = w['binding']; fixture = fixture_ids is not None
    ids = np.asarray(fixture_ids if fixture else w['anchors'][start:stop], dtype=np.int64)
    sub = out / ('fixture' if fixture else 'chunks'); sub.mkdir(parents=True, exist_ok=True)
    name = f'chunk_{index:06d}'; marker = sub / (name + '.json'); payload = sub / (name + '.npz')
    bh = parent.sha(out / 'binding.json'); ih = _hash_bytes(ids)
    if marker.exists():
        m = json.loads(marker.read_text())
        invalid = (m.get('binding_sha256') != bh or m.get('fixture') != fixture or
                   m.get('start') != start or m.get('stop') != stop or m.get('rows') != len(ids) or
                   m.get('fixture_ids_sha256' if fixture else 'anchor_ids_sha256') != ih or
                   m.get('fixture_file_sha256') != fixture_file_sha or
                   m.get('metadata_identity') != _identity(payload) or
                   m.get('metadata_sha256') != parent.sha(payload) or
                   set(m.get('mean_sha256', {})) != {str(x) for x in RADII})
        if not fixture:
            invalid |= any(m.get('mean_file_identities', {}).get(str(r)) != _identity(out / f'means_{r}.npy')
                           for r in RADII) or not _mean_slices_match(out, start, stop, m.get('mean_sha256', {}))
        if invalid:
            raise ValueError(f'Completed descriptive chunk {index} changed')
        return m
    t0 = time.monotonic(); io0 = _process_io()
    records = [_one(w['c'], w['bank_ids'], w['bank'], int(i)) for i in ids]
    means = np.stack([record.pop('mean') for record in records])
    fields = {key: np.asarray([r[key] for r in records]) for key in records[0]}
    mean_sha = {}; mean_identity = {}
    if fixture:
        fields['mean'] = means
        mean_sha = {str(r): hashlib.sha256(means[:, j].tobytes()).hexdigest()
                    for j, r in enumerate(RADII)}
    else:
        for j, radius in enumerate(RADII):
            arr = np.load(out / f'means_{radius}.npy', mmap_mode='r+', allow_pickle=False)
            arr[start:stop] = means[:, j]; arr.flush(); del arr
            mean_sha[str(radius)] = hashlib.sha256(means[:, j].tobytes()).hexdigest()
            mean_identity[str(radius)] = _identity(out / f'means_{radius}.npy')
    tmp = sub / f'{name}.{os.getpid()}.tmp.npz'
    np.savez(tmp, **fields); os.replace(tmp, payload)
    m = {'schema': 'national_a_descriptive_chunk/1', 'fixture': fixture, 'index': index,
         'start': start, 'stop': stop, 'rows': len(ids),
         'fixture_ids_sha256' if fixture else 'anchor_ids_sha256': ih,
         'fixture_file_sha256': fixture_file_sha,
         'binding_sha256': bh, 'metadata_identity': _identity(payload),
         'metadata_sha256': parent.sha(payload), 'mean_sha256': mean_sha,
         'mean_file_identities': mean_identity,
         'available_per_radius': np.sum(fields['available'], axis=0).astype(int).tolist(),
         'singleton_per_radius': np.sum(fields['singleton'], axis=0).astype(int).tolist(),
         'elapsed_seconds': time.monotonic() - t0,
         'process_io_start': io0, 'process_io_end': _process_io(),
         'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         'completed_unix': time.time()}
    parent.save_json(marker, m)
    return m


def contexts(root=ROOT, out=OUT, *, workers=8, chunk_size=512, qualification_anchor_ids=None):
    root, out = Path(root), Path(out)
    b, materialized = _bound(root, out)
    if b['chunk_size'] != chunk_size:
        raise ValueError('Chunk size differs from bound descriptive run')
    fixture = qualification_anchor_ids is not None
    if fixture:
        p = Path(qualification_anchor_ids)
        ids = np.load(p, allow_pickle=False)
        anchors = np.load(materialized / 'anchors.npy', mmap_mode='r', allow_pickle=False)
        pos = np.searchsorted(anchors, ids)
        if ids.dtype != np.int64 or ids.ndim != 1 or not 1 <= len(ids) <= 32 or \
                len(np.unique(ids)) != len(ids) or np.any(pos >= len(anchors)) or \
                not np.array_equal(anchors[pos], ids):
            raise ValueError('Fixture IDs must be 1..32 distinct approved anchors')
        tasks = [(0, 0, len(ids), ids, parent.sha(p))]
    else:
        tasks = [(i, start, min(start + chunk_size, b['anchor_count']), None, None)
                 for i, start in enumerate(range(0, b['anchor_count'], chunk_size))]
    if not 1 <= workers <= (os.cpu_count() or 1):
        raise ValueError('Workers must fit available logical CPUs')
    lock = out / ('fixture.lock' if fixture else 'contexts.lock')
    with lock.open('a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not fixture:
            for radius in RADII:
                parent._open_or_create(out / f'means_{radius}.npy', np.float64,
                                       (b['anchor_count'], AXES))
        _init_worker(root, out)
        t0 = time.monotonic(); done = []
        def progress(m):
            done.append(m)
            total = sum(x['rows'] for x in done); target = len(ids) if fixture else b['anchor_count']
            elapsed = time.monotonic() - t0
            result = {'schema': 'national_a_descriptive_status/1', 'fixture': fixture,
                      'complete': total == target, 'rows_completed': total,
                      'chunks_completed': len(done), 'target_rows': target,
                      'target_chunks': len(tasks), 'binding_sha256': parent.sha(out / 'binding.json'),
                      'available_per_radius': np.sum([x['available_per_radius'] for x in done], axis=0).astype(int).tolist(),
                      'singleton_per_radius': np.sum([x['singleton_per_radius'] for x in done], axis=0).astype(int).tolist(),
                      'elapsed_seconds_this_attempt': elapsed,
                      'eta_seconds': elapsed / total * (target - total) if total else None}
            parent.save_json(out / ('fixture/status.json' if fixture else 'status.json'), result)
            return result
        if workers == 1:
            for task in tasks: result = progress(_chunk(task))
        else:
            with mp.get_context('fork').Pool(workers, initializer=_child_init) as pool:
                for item in pool.imap_unordered(_chunk, tasks, chunksize=1): result = progress(item)
        return result


def status(root=ROOT, out=OUT):
    b, materialized = _bound(root, out)
    sub = Path(out) / 'chunks'; seen = set(); count = 0
    for p in sorted(sub.glob('chunk_*.json')) if sub.exists() else []:
        m = json.loads(p.read_text()); i = m.get('index')
        start = i * b['chunk_size'] if isinstance(i, int) else -1
        stop = min(start + b['chunk_size'], b['anchor_count'])
        if i in seen or m.get('fixture') is not False or m.get('start') != start or \
                m.get('stop') != stop or m.get('rows') != stop - start or \
                m.get('binding_sha256') != parent.sha(Path(out) / 'binding.json') or \
                m.get('metadata_identity') != _identity(sub / (p.stem + '.npz')) or \
                m.get('metadata_sha256') != parent.sha(sub / (p.stem + '.npz')) or \
                any(m.get('mean_file_identities', {}).get(str(r)) != _identity(Path(out) / f'means_{r}.npy')
                    for r in RADII) or not _mean_slices_match(out, start, stop, m.get('mean_sha256', {})):
            raise ValueError(f'Invalid completed descriptive chunk {p}')
        seen.add(i); count += m['rows']
    return {'schema': 'national_a_descriptive_status/1', 'complete': count == b['anchor_count'],
            'rows_completed': count, 'chunks_completed': len(seen),
            'target_rows': b['anchor_count'],
            'target_chunks': (b['anchor_count'] + b['chunk_size'] - 1) // b['chunk_size'],
            'binding_sha256': parent.sha(Path(out) / 'binding.json')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'fixture', 'contexts', 'status'))
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--chunk-size', type=int, default=512)
    p.add_argument('--qualification-anchor-ids', type=Path)
    a = p.parse_args()
    if a.stage == 'prepare': result = prepare(a.root, a.output, a.chunk_size)
    elif a.stage == 'fixture':
        if a.qualification_anchor_ids is None: p.error('fixture requires --qualification-anchor-ids')
        result = contexts(a.root, a.output, workers=1, chunk_size=a.chunk_size,
                          qualification_anchor_ids=a.qualification_anchor_ids)
    elif a.stage == 'contexts':
        result = contexts(a.root, a.output, workers=a.workers, chunk_size=a.chunk_size)
    else: result = status(a.root, a.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
