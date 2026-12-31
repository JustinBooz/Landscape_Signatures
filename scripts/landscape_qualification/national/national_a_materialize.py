"""Finite, resumable national Package A score bank and public context fields.

Production score access is refused unless the bound national protocol is frozen.
The only numerical source is the October float32 capture-mean release.  Context
means are exact full-donor float64 reductions; the 500 m draw is separate.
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
    from .package_a_contexts import PackageAContexts, ROOT
    from .national_score_store import NationalScoreStore, SCORES, PLACES
    from .package_a_prepare import _draw, _process_io
except ImportError:
    from package_a_contexts import PackageAContexts, ROOT
    from national_score_store import NationalScoreStore, SCORES, PLACES
    from package_a_prepare import _draw, _process_io

HERE = Path(__file__).resolve()
OUT = ROOT / 'package_a_national_20261231/materialized'
FREEZE = ROOT / 'package_a_national_20261231/protocol_freeze.json'
RADII = (100, 250, 500, 1000)
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
AXES = 2112
TARGET = 1_298_354
_WORK = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def source_freeze(root):
    freeze_path = root / 'package_a_national_20261231/protocol_freeze.json'
    f = json.loads(freeze_path.read_text())
    if f.get('schema') != 'national_package_a_protocol_freeze/1' or \
            f.get('status') != 'frozen_before_new_score_reads' or \
            f.get('model_sha256') != MODEL or f.get('seed') != 20261231 or \
            f.get('public_radii_m') != list(RADII) or \
            f.get('source_precision') != 'float32' or \
            f.get('stored_mean_precision') != 'float64' or \
            f.get('target_public_anchors') != TARGET or \
            sha(f['protocol_path']) != f['protocol_sha256']:
        raise ValueError('National Package A protocol freeze/binding mismatch')
    return f, sha(freeze_path)


def rosters(c):
    track = c.catalog['capture_track']
    safe = c.donor_eligible | ((track == 1) | (track == 2)) & \
        ~c.identity_has_protected_test & ~c.group_has_protected_test
    local = c.catalog['score_access'] & c.catalog['complete_four_supported'] & safe
    anchor = local & (c.attachments['public']['status'] == 1)
    if np.any(local & (track == 3)) or np.any(anchor & (track == 3)):
        raise PermissionError('Protected test row selected')
    return np.flatnonzero(local), np.flatnonzero(anchor)


def metadata_binding(root, out, c, freeze_sha, *, chunk_size):
    local_rows, anchor_rows = rosters(c)
    if len(anchor_rows) != TARGET:
        raise ValueError(f'Anchor count {len(anchor_rows)} differs from frozen {TARGET}')
    b = dict(schema='national_a_materialize/1', protocol_freeze_sha256=freeze_sha,
             protocol_sha256=json.loads((root / 'package_a_national_20261231/protocol_freeze.json').read_text())['protocol_sha256'],
             model=MODEL, axes=AXES, radii_m=list(RADII), chunk_size=int(chunk_size),
             catalog_binding=c.binding, source_scores_sha256=sha(SCORES),
             source_places_sha256=sha(PLACES), source_code_sha256=sha(HERE),
             bank_rows=int(len(local_rows)), anchor_count=int(len(anchor_rows)),
             bank_ids_sha256=hashlib.sha256(c.ids[local_rows].tobytes()).hexdigest(),
             anchor_ids_sha256=hashlib.sha256(c.ids[anchor_rows].tobytes()).hexdigest())
    return b, local_rows, anchor_rows


def _open_or_create(path, dtype, shape):
    if path.exists():
        arr = np.load(path, mmap_mode='r+', allow_pickle=False)
        if arr.dtype != dtype or arr.shape != shape:
            raise ValueError(f'Existing array schema mismatch: {path}')
        return arr
    tmp = path.with_name(path.name + '.tmp')
    arr = np.lib.format.open_memmap(tmp, mode='w+', dtype=dtype, shape=shape)
    arr.flush(); del arr
    os.replace(tmp, path)
    return np.load(path, mmap_mode='r+', allow_pickle=False)


def file_identity(path):
    s = Path(path).stat()
    return dict(device=s.st_dev, inode=s.st_ino, bytes=s.st_size)


def prepare(root=ROOT, out=OUT, chunk_size=512):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _prepare_locked(root, out, chunk_size)


def _prepare_locked(root, out, chunk_size):
    _, freeze_sha = source_freeze(root)
    c = PackageAContexts(root, modes=('public',))
    b, local_rows, anchor_rows = metadata_binding(root, out, c, freeze_sha, chunk_size=chunk_size)
    bp = out / 'binding.json'
    if bp.exists():
        if json.loads(bp.read_text()) != b:
            raise ValueError('Existing materialization has different binding')
    else:
        for name, ids in [('bank_ids.npy', c.ids[local_rows]),
                          ('anchors.npy', c.ids[anchor_rows]),
                          ('anchor_rows.npy', anchor_rows.astype(np.int32))]:
            tmp = out / (name + '.tmp')
            with tmp.open('wb') as fh:
                np.save(fh, ids)
            os.replace(tmp, out / name)
        save_json(bp, b)
    for name, digest in [('bank_ids.npy', b['bank_ids_sha256']),
                         ('anchors.npy', b['anchor_ids_sha256'])]:
        arr = np.load(out / name, mmap_mode='r', allow_pickle=False)
        if hashlib.sha256(np.asarray(arr).tobytes()).hexdigest() != digest:
            raise ValueError(f'{name} changed')
    return b


def _bound(root, out):
    root, out = Path(root), Path(out)
    _, freeze_sha = source_freeze(root)
    b = json.loads((out / 'binding.json').read_text())
    if b.get('protocol_freeze_sha256') != freeze_sha or b.get('source_code_sha256') != sha(HERE) or \
            b.get('source_scores_sha256') != sha(SCORES) or b.get('source_places_sha256') != sha(PLACES):
        raise ValueError('Materialization binding changed')
    return b


def gather(root=ROOT, out=OUT):
    root, out = Path(root), Path(out)
    b = _bound(root, out)
    lock = out / 'gather.lock'
    with lock.open('a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ids = np.load(out / 'bank_ids.npy', mmap_mode='r', allow_pickle=False)
        if len(ids) != b['bank_rows'] or hashlib.sha256(np.asarray(ids).tobytes()).hexdigest() != b['bank_ids_sha256']:
            raise ValueError('Bank ID roster changed')
        bank = _open_or_create(out / 'bank.npy', np.float32, (len(ids), AXES))
        bank_identity = file_identity(out / 'bank.npy')
        old = out / 'bank_receipt.json'
        if old.exists():
            prior = json.loads(old.read_text())
            if prior.get('binding_sha256') != sha(out / 'binding.json') or prior.get('bank_identity') != bank_identity:
                raise ValueError('Existing complete bank has changed identity')
            return prior
        store = NationalScoreStore(eligible_capture_ids=ids, expected_model=MODEL)
        done = out / 'gather_shards'; done.mkdir(exist_ok=True)
        start = time.monotonic(); io0 = _process_io()
        for bucket in range(store.shard_count):
            marker = done / f'{bucket:03d}.json'
            positions = np.flatnonzero(ids % store.shard_count == bucket)
            if marker.exists():
                m = json.loads(marker.read_text())
                if m.get('binding_sha256') != sha(out / 'binding.json') or m.get('rows') != len(positions) or \
                        m.get('bucket') != bucket or m.get('bank_identity') != bank_identity or not m.get('payload_sha256'):
                    raise ValueError(f'Completed gather shard {bucket} binding changed')
                continue
            got = store.get(np.asarray(ids[positions]))
            if not got['found'].all() or not np.all(got['n_views'] == 4) or \
                    not np.isfinite(got['scores']).all() or got['scores'].dtype != np.float32:
                raise ValueError(f'Observed source score support failed in shard {bucket}')
            bank[positions] = got['scores']
            bank.flush()
            save_json(marker, dict(schema='national_a_gather_shard/1', bucket=bucket,
                                   rows=int(len(positions)), binding_sha256=sha(out / 'binding.json'),
                                   bank_identity=bank_identity,
                                   payload_sha256=hashlib.sha256(got['scores'].tobytes()).hexdigest(),
                                   source_shard=str(store.shard_paths[bucket]),
                                   source_shard_bytes=store.shard_paths[bucket].stat().st_size,
                                   completed_unix=time.time()))
        if len(list(done.glob('[0-9][0-9][0-9].json'))) != store.shard_count:
            raise ValueError('Source bank has incomplete shards')
        save_json(out / 'bank_receipt.json', dict(schema='national_a_bank/1', status='complete',
                   binding_sha256=sha(out / 'binding.json'), rows=len(ids), axes=AXES,
                   dtype='float32', bank_identity=bank_identity, bank_sha256=sha(out / 'bank.npy'),
                   protected_test_reads=0, source_shards=store.shard_count,
                   elapsed_seconds=time.monotonic()-start, process_io_start=io0,
                   process_io_end=_process_io(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def _weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / (len(counts) * counts[inverse])
    return w / w.sum(), len(counts)


def _moments(bank, indices, weights, block=256):
    mean = np.zeros(AXES, np.float64)
    for start in range(0, len(indices), block):
        x = np.asarray(bank[indices[start:start+block]], dtype=np.float64)
        mean += np.einsum('i,ij->j', weights[start:start+block], x, optimize=False)
    trace = 0.0
    for start in range(0, len(indices), block):
        x = np.asarray(bank[indices[start:start+block]], dtype=np.float64)
        delta = x - mean
        trace += float(np.dot(weights[start:start+block], np.einsum('ij,ij->i', delta, delta)))
    return mean, trace


def _one(c, bank_ids, bank, anchor_id):
    route = c.route(int(anchor_id), radii=RADII, mode='public', complete_four_only=True,
                    exclude_same_group=True)
    row = route['catalog_row']; distance = route['donor_distance_m']
    drow = route['donor_catalog_rows']; did = route['donor_capture_ids']
    out = dict(capture_id=int(anchor_id), capture_e=float(c.catalog['capture_e'][row]),
               capture_n=float(c.catalog['capture_n'][row]), group_id=int(c.catalog['group_id'][row]),
               source_code=int(c.catalog['source_code'][row]), capture_track=int(c.catalog['capture_track'][row]),
               year=int(c.catalog['year'][row]), season=int(c.catalog['season'][row]),
               source_offset_m=float(route['source_offset_m']),
               mean=np.full((4, AXES), np.nan, np.float64),
               trace_variance=np.full(4, np.nan, np.float64),
               donor_count=np.zeros(4, np.int32), group_count=np.zeros(4, np.int32),
               ess=np.full(4, np.nan, np.float64), supported=np.zeros(4, bool),
               source_counts=np.zeros((4, 4), np.int32), season_counts=np.zeros((4, 5), np.int32),
               source_weight_mass=np.full((4, 4), np.nan, np.float64),
               season_weight_mass=np.full((4, 5), np.nan, np.float64),
               year_min=np.full(4, -1, np.int32), year_max=np.full(4, -1, np.int32),
               year_distinct=np.zeros(4, np.int32), year_unknown_count=np.zeros(4, np.int32),
               same_group_removed=route['same_group_candidate_counts'].astype(np.int32),
               draw_500_id=np.full(128, -1, np.int64), draw_500_weight=np.zeros(128, np.float64),
               draw_500_count=0, draw_500_unique=0, draw_500_exact=False)
    for j, radius in enumerate(RADII):
        use = distance <= radius
        dr = drow[use]; di = did[use]
        groups = c.catalog['group_id'][dr]
        out['donor_count'][j] = len(dr)
        out['group_count'][j] = len(np.unique(groups))
        source = c.catalog['source_code'][dr]
        for code in range(4): out['source_counts'][j, code] = np.count_nonzero(source == code)
        season = c.catalog['season'][dr]
        for code in range(5): out['season_counts'][j, code] = np.count_nonzero(season == code)
        year = c.catalog['year'][dr]
        out['year_unknown_count'][j] = int(np.count_nonzero(year < 0))
        known_year = year[year >= 0]
        if len(known_year):
            out['year_min'][j] = int(np.min(known_year)); out['year_max'][j] = int(np.max(known_year))
            out['year_distinct'][j] = len(np.unique(known_year))
        if len(dr) < 8 or out['group_count'][j] < 2:
            continue
        pos = np.searchsorted(bank_ids, di)
        if np.any(pos >= len(bank_ids)) or not np.array_equal(bank_ids[pos], di):
            raise ValueError('Routed donor absent from approved source bank')
        weights, _ = _weights(groups)
        out['source_weight_mass'][j] = np.bincount(source, weights=weights, minlength=4)[:4]
        out['season_weight_mass'][j] = np.bincount(season, weights=weights, minlength=5)[:5]
        out['mean'][j], out['trace_variance'][j] = _moments(bank, pos, weights)
        out['ess'][j] = 1.0 / np.square(weights).sum()
        out['supported'][j] = True
        if j == 2:
            # Original Package A seed, donor order, and replacement rule.
            ids, ww, _, unique = _draw(c, dr, di, anchor_id, radius, 'group_equal')
            out['draw_500_id'] = ids; out['draw_500_weight'] = ww
            out['draw_500_count'] = int(np.count_nonzero(ids >= 0))
            out['draw_500_unique'] = unique
            out['draw_500_exact'] = len(di) <= 128
    return out


def _init_worker(root, out):
    # Called once in the parent before fork. The large graph's pages are shared.
    global _WORK
    b = json.loads((Path(out) / 'binding.json').read_text())
    c = PackageAContexts(root, modes=('public',))
    if c.binding != b['catalog_binding']:
        raise ValueError('Catalog, identity or graph changed after materialization binding')
    bank_ids = np.load(Path(out) / 'bank_ids.npy', mmap_mode='r', allow_pickle=False)
    anchors = np.load(Path(out) / 'anchors.npy', mmap_mode='r', allow_pickle=False)
    if hashlib.sha256(np.asarray(bank_ids).tobytes()).hexdigest() != b['bank_ids_sha256'] or \
            hashlib.sha256(np.asarray(anchors).tobytes()).hexdigest() != b['anchor_ids_sha256']:
        raise ValueError('Bank or anchor roster changed after binding')
    _ = c.graph
    _WORK = dict(c=c, out=Path(out), bank_ids=bank_ids,
                 bank=np.load(Path(out) / 'bank.npy', mmap_mode='r'),
                 anchors=anchors)


def _child_init():
    if not _WORK:
        raise RuntimeError('Fork worker did not inherit the read-only bank/graph')


def _chunk(task):
    index, start, stop, fixture_ids = task
    w = _WORK; out = w['out']; b = json.loads((out / 'binding.json').read_text())
    fixture = fixture_ids is not None
    ids = np.asarray(fixture_ids if fixture else w['anchors'][start:stop], dtype=np.int64)
    sub = out / ('../code_check/fixture' if fixture else 'chunks')
    sub = sub.resolve(); sub.mkdir(parents=True, exist_ok=True)
    name = f'chunk_{index:06d}'
    marker = sub / (name + '.json')
    if marker.exists():
        m = json.loads(marker.read_text())
        invalid = m.get('binding_sha256') != sha(out / 'binding.json') or \
                m.get('anchor_ids_sha256') != hashlib.sha256(ids.tobytes()).hexdigest() or \
                m.get('start') != start or m.get('stop') != stop or m.get('rows') != len(ids) or \
                file_identity(sub / (name + '.npz')) != m.get('metadata_identity') or \
                not m.get('metadata_sha256') or not m.get('mean_sha256')
        if not fixture:
            invalid = invalid or any(
                file_identity(out / f'means_{radius}.npy') != m.get('mean_file_identities', {}).get(str(radius))
                for radius in RADII)
        if invalid:
            raise ValueError(f'Completed chunk {index} binding/size mismatch')
        return m
    t0 = time.monotonic(); io0 = _process_io()
    rows = [_one(w['c'], w['bank_ids'], w['bank'], int(a)) for a in ids]
    means = np.stack([r.pop('mean') for r in rows])
    fields = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    if fixture:
        fields['mean'] = means
        mean_hashes = {str(radius): hashlib.sha256(means[:, j].tobytes()).hexdigest()
                       for j, radius in enumerate(RADII)}
        mean_identities = {}
    else:
        mean_hashes = {}
        mean_identities = {}
        for j, radius in enumerate(RADII):
            arr = np.load(out / f'means_{radius}.npy', mmap_mode='r+', allow_pickle=False)
            arr[start:stop] = means[:, j]
            arr.flush(); del arr
            mean_hashes[str(radius)] = hashlib.sha256(means[:, j].tobytes()).hexdigest()
            mean_identities[str(radius)] = file_identity(out / f'means_{radius}.npy')
    tmp = sub / (name + f'.{os.getpid()}.tmp.npz')
    np.savez(tmp, **fields)
    os.replace(tmp, sub / (name + '.npz'))
    m = dict(schema='national_a_context_chunk/1', index=index, start=start, stop=stop,
             rows=len(ids), fixture=fixture, anchor_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
             binding_sha256=sha(out / 'binding.json'), metadata_bytes=(sub / (name + '.npz')).stat().st_size,
             metadata_identity=file_identity(sub / (name + '.npz')),
             metadata_sha256=sha(sub / (name + '.npz')),
             mean_sha256=mean_hashes, mean_file_identities=mean_identities,
             supported_per_radius=np.sum(fields['supported'], axis=0).astype(int).tolist(),
             elapsed_seconds=time.monotonic()-t0, process_io_start=io0, process_io_end=_process_io(),
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, completed_unix=time.time())
    save_json(marker, m)
    return m


def contexts(root=ROOT, out=OUT, *, workers=8, chunk_size=512, limit=None,
             qualification_anchor_ids=None):
    root, out = Path(root), Path(out)
    b = _bound(root, out)
    receipt = json.loads((out / 'bank_receipt.json').read_text())
    if receipt.get('status') != 'complete' or receipt.get('binding_sha256') != sha(out / 'binding.json'):
        raise ValueError('Source bank is incomplete or differs')
    if receipt.get('bank_identity') != file_identity(out / 'bank.npy'):
        raise ValueError('Source bank identity changed')
    if b['chunk_size'] != chunk_size:
        raise ValueError('Chunk size differs from frozen materialization binding')
    if qualification_anchor_ids is not None:
        ids = np.load(qualification_anchor_ids, allow_pickle=False)
        anchors = np.load(out / 'anchors.npy', mmap_mode='r', allow_pickle=False)
        pos = np.searchsorted(anchors, ids)
        if ids.dtype != np.int64 or ids.shape != (8,) or np.any(pos >= len(anchors)) or \
                not np.array_equal(anchors[pos], ids):
            raise ValueError('Fixture requires eight approved anchor IDs')
        tasks = [(0, 0, 8, ids)]
    else:
        n = b['anchor_count'] if limit is None else min(int(limit), b['anchor_count'])
        if n <= 0: raise ValueError('Limit must be positive')
        if limit is not None and n < b['anchor_count'] and n % chunk_size:
            raise ValueError('Qualification limit must end at a complete chunk boundary')
        tasks = [(i, start, min(start + chunk_size, n), None)
                 for i, start in enumerate(range(0, n, chunk_size))]
    if workers < 1 or workers > 8: raise ValueError('Workers must be 1..8')
    lock = out / ('fixture.lock' if qualification_anchor_ids is not None else 'contexts.lock')
    with lock.open('a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if qualification_anchor_ids is None:
            for radius in RADII:
                _open_or_create(out / f'means_{radius}.npy', np.float64, (b['anchor_count'], AXES))
        t0 = time.monotonic(); results = []
        _init_worker(root, out)
        def progress(m):
            results.append(m)
            elapsed = time.monotonic() - t0
            completed_rows = sum(x['rows'] for x in results)
            remaining_rows = max(0, b['anchor_count'] - completed_rows)
            result = dict(schema='national_a_contexts_status/1', fixture=qualification_anchor_ids is not None,
                          chunks_completed=len(results), rows_completed=completed_rows,
                          supported_per_radius=np.sum([x['supported_per_radius'] for x in results], axis=0).astype(int).tolist(),
                          target_rows=b['anchor_count'], complete=(qualification_anchor_ids is None and completed_rows == b['anchor_count']),
                          elapsed_seconds=elapsed, eta_seconds=(elapsed / completed_rows * remaining_rows if completed_rows else None),
                          binding_sha256=sha(out / 'binding.json'))
            save_json((out / '../code_check/fixture/status.json').resolve() if qualification_anchor_ids is not None else out / 'status.json', result)
            return result
        if workers == 1:
            for task in tasks: result = progress(_chunk(task))
        else:
            with mp.get_context('fork').Pool(workers, initializer=_child_init) as pool:
                for m in pool.imap_unordered(_chunk, tasks, chunksize=1):
                    result = progress(m)
        return result


def status(root=ROOT, out=OUT):
    out = Path(out); b = _bound(root, out)
    bank = out / 'bank_receipt.json'
    bank_complete = bank.exists() and json.loads(bank.read_text()).get('binding_sha256') == sha(out / 'binding.json')
    chunks = out / 'chunks'; complete = 0; rows = 0
    seen = set()
    for p in sorted(chunks.glob('chunk_*.json')) if chunks.exists() else []:
        m = json.loads(p.read_text())
        if m.get('binding_sha256') != sha(out / 'binding.json') or \
                file_identity(chunks / (p.stem + '.npz')) != m.get('metadata_identity') or \
                not m.get('metadata_sha256') or not m.get('mean_sha256') or \
                any(file_identity(out / f'means_{radius}.npy') != m.get('mean_file_identities', {}).get(str(radius))
                    for radius in RADII):
            raise ValueError(f'Completed chunk receipt changed: {p}')
        index = m.get('index')
        expected_start = index * b['chunk_size'] if isinstance(index, int) else -1
        expected_stop = min(expected_start + b['chunk_size'], b['anchor_count'])
        if index in seen or m.get('start') != expected_start or m.get('stop') != expected_stop or \
                m.get('rows') != expected_stop - expected_start:
            raise ValueError(f'Invalid completed chunk range: {p}')
        seen.add(index)
        complete += 1; rows += m['rows']
    return dict(bank_complete=bank_complete, chunks_completed=complete, rows_completed=rows,
                complete=bank_complete and rows == b['anchor_count'], target_rows=b['anchor_count'],
                target_chunks=(b['anchor_count'] + b['chunk_size'] - 1)//b['chunk_size'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'gather', 'contexts', 'fixture', 'status'))
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--chunk-size', type=int, default=512)
    p.add_argument('--limit', type=int)
    p.add_argument('--qualification-anchor-ids', type=Path)
    a = p.parse_args()
    if a.stage == 'prepare': result = prepare(a.root, a.output, a.chunk_size)
    elif a.stage == 'gather': result = gather(a.root, a.output)
    elif a.stage == 'contexts': result = contexts(a.root, a.output, workers=a.workers, chunk_size=a.chunk_size, limit=a.limit)
    elif a.stage == 'fixture':
        if a.qualification_anchor_ids is None: p.error('fixture requires --qualification-anchor-ids')
        result = contexts(a.root, a.output, workers=1, chunk_size=a.chunk_size,
                          qualification_anchor_ids=a.qualification_anchor_ids)
    else: result = status(a.root, a.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
