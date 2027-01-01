"""Durable national A tiled-analogue catalogue, using the qualified search_one unchanged.

Full and fixed-ID smoke outputs are separate. This module does not change the
scientific retrieval method or compute national exact truth.
"""
from __future__ import annotations

import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import concurrent.futures as cf
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import resource
import signal
import time

import numpy as np
from threadpoolctl import threadpool_limits

try:
    from . import national_a_tiled_retrieval as tiled
except ImportError:
    import national_a_tiled_retrieval as tiled

HERE = Path(__file__).resolve()
PROTOCOL = HERE.parents[3] / 'v2/package_a_catalogue_protocol_20270101.md'
DEFAULT_ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231')
DEFAULT_INDEX = DEFAULT_ROOT / 'tiled_20261231'
DEFAULT_OUT = DEFAULT_ROOT / 'catalogue_20270101'
N_ANCHORS = 1_298_354
N_CONTEXT = 1_296_650
MIN_AVAILABLE_BYTES = 16 << 30
FAMILIES = tuple(tiled.FAMILIES)
CHANNELS = tuple(tiled.CHANNELS)
_SHARED = None
_STOP = False
_THREAD_LIMIT = None


def _sha(path):
    return tiled.old.sha256(Path(path))


def _json(path):
    return json.loads(Path(path).read_text())


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def _atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); _fsync_dir(path.parent)


def _atomic_npz(path, arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); _fsync_dir(path.parent)


def _mem_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable; refuse new work')


def _cgroup_root():
    for row in Path('/proc/self/cgroup').read_text().splitlines():
        if row.startswith('0::'):
            return Path('/sys/fs/cgroup') / row.split('::', 1)[1].lstrip('/')
    raise RuntimeError('Cgroup v2 memory scope unavailable')


def _resource_snapshot():
    root = _cgroup_root()
    def number(name):
        value = (root / name).read_text().strip()
        return None if value == 'max' else int(value)
    events = {}
    for row in (root / 'memory.events').read_text().splitlines():
        key, value = row.split()
        events[key] = int(value)
    return {'mem_available_bytes': _mem_available(), 'cgroup_path': str(root),
            'cgroup_current_bytes': number('memory.current'),
            'cgroup_high_bytes': number('memory.high'),
            'cgroup_max_bytes': number('memory.max'),
            'cgroup_events': events}


def _resource_reason(baseline):
    now = _resource_snapshot()
    if now['mem_available_bytes'] < MIN_AVAILABLE_BYTES:
        return 'host_memory_pressure', now
    if now['cgroup_path'] != baseline['cgroup_path']:
        raise RuntimeError('Cgroup scope changed during catalogue run')
    before, after = baseline['cgroup_events'], now['cgroup_events']
    if any(after.get(k, 0) > before.get(k, 0) for k in ('oom', 'oom_kill', 'max')):
        raise RuntimeError('Catalogue cgroup OOM/max event increased')
    current, high, maximum = (now[k] for k in ('cgroup_current_bytes', 'cgroup_high_bytes', 'cgroup_max_bytes'))
    if high is not None and current >= high:
        return 'cgroup_memory_high', now
    if maximum is not None and current >= maximum - (4 << 30):
        return 'cgroup_memory_max_headroom', now
    if after.get('high', 0) > before.get('high', 0):
        return 'cgroup_memory_high_event', now
    return None, now


def _stop_signal(_signum, _frame):
    global _STOP
    _STOP = True


def _admission(data, indexes_out):
    panels = tiled.checked_panels(data, indexes_out)
    index_path = Path(indexes_out) / 'indexes.json'
    audit_path = Path(indexes_out) / 'audit.json'
    manifest = _json(index_path)
    audit = _json(audit_path)  # one bounded admission read, never per shard
    expected = {'binding_sha256': data.binding_sha,
                'panel_sha256': _sha(Path(indexes_out) / 'panels.json')}
    if any(manifest.get(k) != v for k, v in expected.items()) or \
            any(audit.get(k) != v for k, v in {**expected,
                'index_manifest_sha256': _sha(index_path),
                'protocol_sha256': data.protocol_sha}.items()) or \
            audit.get('schema') != 'national_a_tiled_audit/1' or \
            audit.get('fresh_admitted') is not True or audit.get('zero_local_admitted') is not True:
        raise ValueError('Qualified tiled audit, index or panel binding differs')
    return {'panels_sha256': expected['panel_sha256'],
            'indexes_sha256': _sha(index_path), 'audit_sha256': _sha(audit_path)}


def _binding(data, index_out, chunk_size):
    if not 1 <= chunk_size <= 128:
        raise ValueError('Query chunk size must be 1..128')
    if data.n != N_ANCHORS or int(data.support.sum()) != N_CONTEXT:
        raise ValueError('Qualified national query population differs')
    inputs = _admission(data, index_out)
    return {'schema': 'national_a_catalogue_binding/1',
            'source_code_sha256': _sha(HERE),
            'tiled_source_sha256': _sha(Path(tiled.__file__)),
            'retrieval_source_sha256': _sha(Path(tiled.old.__file__)),
            'protocol_sha256': _sha(PROTOCOL),
            'tiled_protocol_sha256': data.protocol_sha,
            'descriptive_binding_sha256': data.binding_sha,
            'materialized_binding_sha256': data.original_sha,
            'anchor_ids_sha256': tiled.digest_ids(data.ids),
            'anchor_count': data.n, 'context500_available_count': N_CONTEXT,
            'channel_names': list(CHANNELS), 'provider_names': list(FAMILIES),
            'top_k': tiled.K, 'axes': tiled.DIM, 'query_chunk_size': chunk_size,
            'geographic_minimum_m': tiled.MIN,
            'tile_size_m': tiled.TILE, 'exact_tile_max': tiled.EXACT_TILE,
            'start_k': tiled.START_K, 'start_ef': tiled.START_EF,
            **inputs}


def prepare(root=DEFAULT_ROOT, index_out=DEFAULT_INDEX, out=DEFAULT_OUT, chunk_size=16):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = tiled.Data(root, vectors=False)
        b = _binding(data, index_out, chunk_size)
        path = out / 'binding.json'
        if path.exists():
            if _json(path) != b: raise ValueError('Catalogue binding differs')
        else: _atomic_json(path, b)
        return b


def _checked_binding(root, index_out, out):
    data = tiled.Data(root, vectors=False)
    b = _json(Path(out) / 'binding.json')
    if b != _binding(data, index_out, b['query_chunk_size']):
        raise ValueError('Catalogue source, protocol, population or index binding changed')
    return data, b


def _scope(out, binding, data, mode, index_out, *, create=True):
    if mode == 'full':
        scope = Path(out) / 'full'; ids = data.ids
        scope_binding = {'schema': 'national_a_catalogue_scope/1', 'mode': mode,
                         'binding_sha256': _sha(Path(out) / 'binding.json'),
                         'query_ids_sha256': tiled.digest_ids(ids),
                         'query_count': len(ids), 'query_chunk_size': binding['query_chunk_size']}
    elif mode == 'smoke':
        selection_path = Path(index_out) / 'parallel_benchmark_selection.json'
        selection = _json(selection_path)
        ids = np.asarray(selection['selected_ids'], np.int64)
        if len(ids) != 16 or len(np.unique(ids)) != 16 or \
                tiled.digest_ids(ids) != selection.get('selected_ids_sha256') or \
                selection.get('binding_sha256') != data.binding_sha or \
                selection.get('panels_sha256') != binding['panels_sha256'] or \
                selection.get('protocol_sha256') != data.protocol_sha:
            raise ValueError('Fixed 16-query smoke selection differs')
        scope = Path(out) / 'smoke' / tiled.digest_ids(ids)[:16]
        scope_binding = {'schema': 'national_a_catalogue_scope/1', 'mode': mode,
                         'binding_sha256': _sha(Path(out) / 'binding.json'),
                         'query_ids_sha256': tiled.digest_ids(ids),
                         'selection_sha256': _sha(selection_path),
                         'query_count': len(ids), 'query_chunk_size': binding['query_chunk_size']}
    else: raise ValueError('Unknown catalogue scope')
    if create:
        scope.mkdir(parents=True, exist_ok=True)
    p = scope / 'scope.json'
    if p.exists():
        if _json(p) != scope_binding: raise ValueError('Catalogue scope binding differs')
    elif create: _atomic_json(p, scope_binding)
    else: raise FileNotFoundError('Catalogue scope has not been started')
    return scope, ids, scope_binding


def _record_failure(scope, binding_sha, done, exc, phase, resources=None):
    path = Path(scope) / 'failures' / f'failure_{time.time_ns()}_{os.getpid()}.json'
    _atomic_json(path, {'schema': 'national_a_catalogue_failure/1',
        'binding_sha256': binding_sha, 'phase': phase,
        'error_type': type(exc).__name__, 'error': str(exc),
        'completed_chunks': len(done), 'completed_rows': sum(x['rows'] for x in done.values()),
        'resource_snapshot': resources, 'time_unix': time.time()})
    return path


def _chunk_paths(scope, index):
    base = Path(scope) / 'shards' / f'chunk_{index:06d}'
    return base.with_suffix('.npz'), base.with_suffix('.json')


def _valid_chunk(scope, index, ids, scope_sha, chunk_size):
    payload, receipt = _chunk_paths(scope, index)
    start, stop = index * chunk_size, min((index + 1) * chunk_size, len(ids))
    if not receipt.exists():
        return False  # an unreceipted payload is an orphan and must be redone
    if not payload.exists():
        raise ValueError(f'Receipted catalogue shard missing: {payload}')
    m = _json(receipt)
    expected = {'schema': 'national_a_catalogue_shard/1', 'index': index,
                'start': start, 'stop': stop, 'rows': stop - start,
                'scope_sha256': scope_sha,
                'query_ids_sha256': tiled.digest_ids(ids[start:stop]),
                'payload_identity': tiled.file_id(payload),
                'payload_sha256': _sha(payload)}
    if any(m.get(k) != v for k, v in expected.items()) or \
            m.get('applicable_searches') != 3 * (stop - start + m.get('context500_queries', -999)):
        raise ValueError(f'Completed catalogue shard changed: {payload}')
    return m


def _worker_init():
    global _THREAD_LIMIT
    if _SHARED is None: raise RuntimeError('Fork worker did not inherit catalogue data and indexes')
    _THREAD_LIMIT = threadpool_limits(limits=1)
    tiled.old.require_faiss().omp_set_num_threads(1)


def _search_chunk(task):
    index, start, stop, rows, query_ids, scope, scope_sha, chunk_size = task
    data, indexes = _SHARED
    query_ids = np.asarray(query_ids, np.int64)
    rows = np.asarray(rows, np.int64)
    if len(rows) != stop - start or not np.array_equal(data.ids[rows], query_ids):
        raise ValueError('Worker query range differs from frozen roster')
    n = len(rows)
    shape = (n, 2, 3, tiled.K)
    arrays = {'query_id': query_ids,
              'channel_available': np.column_stack((np.ones(n, bool), data.support[rows].astype(bool))),
              'raw_id': np.full(shape, -1, np.int64), 'raw_l2': np.full(shape, np.nan, np.float64),
              'diverse_id': np.full(shape, -1, np.int64), 'diverse_l2': np.full(shape, np.nan, np.float64),
              'raw_count': np.zeros((n, 2, 3), np.uint8),
              'diverse_count': np.zeros((n, 2, 3), np.uint8),
              'raw_shortfall': np.zeros((n, 2, 3), np.uint8),
              'diverse_shortfall': np.zeros((n, 2, 3), np.uint8)}
    diag_names = ('candidate_count', 'boundary_exact_refs', 'small_exact_refs',
                  'fallback_exact_refs', 'ann_candidates', 'inside_tiles', 'crossing_tiles', 'outside_tiles')
    for name in diag_names: arrays[name] = np.full((n, 2, 3), -1, np.int32)
    started = time.monotonic(); io0 = tiled.old.process_io(); searches = 0
    for i, row in enumerate(rows):
        for channel_index, channel in enumerate(CHANNELS):
            if channel == 'context500' and not data.support[row]: continue
            qvec = data.vector(channel, np.asarray([row], np.int64))[0]
            for family in range(3):
                result = tiled.search_one(data, int(row), channel, family, indexes)
                for key, selected in (('raw', result['raw']), ('diverse', result['diverse'])):
                    selected = np.asarray(selected, np.int64)
                    if len(selected) > tiled.K or len(np.unique(selected)) != len(selected):
                        raise ValueError('Qualified search returned invalid top-eight rows')
                    values = tiled.old.exact_distances(qvec, data.vector(channel, selected))
                    if not np.isfinite(values).all() or np.any(values < 0):
                        raise ValueError('Final exact float64 L2 differs')
                    arrays[f'{key}_id'][i, channel_index, family, :len(selected)] = data.ids[selected]
                    arrays[f'{key}_l2'][i, channel_index, family, :len(selected)] = values
                    arrays[f'{key}_count'][i, channel_index, family] = len(selected)
                    arrays[f'{key}_shortfall'][i, channel_index, family] = tiled.K - len(selected)
                for key in diag_names: arrays[key][i, channel_index, family] = result[key]
                searches += 1
    context_count = int(data.support[rows].sum())
    expected = 3 * (n + context_count)
    if searches != expected: raise ValueError('Applicable search accounting differs')
    payload, receipt = _chunk_paths(scope, index)
    _atomic_npz(payload, arrays)
    marker = {'schema': 'national_a_catalogue_shard/1', 'index': index,
              'start': start, 'stop': stop, 'rows': n, 'scope_sha256': scope_sha,
              'query_ids_sha256': tiled.digest_ids(query_ids),
              'payload_identity': tiled.file_id(payload), 'payload_sha256': _sha(payload),
              'context500_queries': context_count, 'applicable_searches': searches,
              'raw_shortfalls': int(arrays['raw_shortfall'][arrays['channel_available']].sum()),
              'diverse_shortfalls': int(arrays['diverse_shortfall'][arrays['channel_available']].sum()),
              'elapsed_seconds': time.monotonic() - started,
              'process_io_start': io0, 'process_io_end': tiled.old.process_io(),
              'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'completed_unix': time.time()}
    _atomic_json(receipt, marker)
    return marker


def _totals(done):
    keys = ('rows', 'applicable_searches', 'context500_queries', 'raw_shortfalls', 'diverse_shortfalls')
    return {key: sum(x[key] for x in done.values()) for key in keys}


def _progress(scope, binding_sha, total, target_chunks, done, started, paused_reason=None, totals=None, attempt_start_rows=0):
    totals = _totals(done) if totals is None else totals
    rows = totals['rows']; searches = totals['applicable_searches']; context = totals['context500_queries']
    elapsed = time.monotonic() - started
    attempt_rows = rows - attempt_start_rows
    if attempt_rows < 0: raise ValueError('Attempt row accounting differs')
    resources = _resource_snapshot()
    result = {'schema': 'national_a_catalogue_progress/1', 'binding_sha256': binding_sha,
              'complete': rows == total and len(done) == target_chunks,
              'rows_completed': rows, 'target_rows': total,
              'chunks_completed': len(done), 'target_chunks': target_chunks,
              'context500_queries_completed': context,
              'applicable_searches_completed': searches,
              'raw_shortfalls': totals['raw_shortfalls'],
              'diverse_shortfalls': totals['diverse_shortfalls'],
              'elapsed_seconds_this_attempt': elapsed,
              'attempt_rows_completed': attempt_rows,
              'eta_seconds': elapsed / attempt_rows * (total - rows) if attempt_rows else None,
              'eta_method': 'elapsed_work_extrapolation_only; capture-ID order has variable geography and cost',
              'resource_snapshot': resources, 'mem_available_bytes': resources['mem_available_bytes'],
              'paused_reason': paused_reason,
              'updated_unix': time.time()}
    _atomic_json(Path(scope) / 'progress.json', result)
    return result


def run(mode, *, root=DEFAULT_ROOT, index_out=DEFAULT_INDEX, out=DEFAULT_OUT,
        workers=8, limit_chunks=None):
    global _SHARED, _STOP
    _STOP = False
    out = Path(out)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resource_baseline = _resource_snapshot()
        data, binding = _checked_binding(root, index_out, out)
        scope, ids, scope_binding = _scope(out, binding, data, mode, index_out)
        scope_sha = _sha(scope / 'scope.json')
        chunk_size = binding['query_chunk_size']
        count = math.ceil(len(ids) / chunk_size)
        if limit_chunks is not None and not 1 <= limit_chunks <= count:
            raise ValueError('limit-chunks outside finite query range')
        if not 1 <= workers <= (os.cpu_count() or 1):
            raise ValueError('Worker count outside available logical CPUs')
        done = {}
        for index in range(count):
            m = _valid_chunk(scope, index, ids, scope_sha, chunk_size)
            if m: done[index] = m
        started = time.monotonic(); totals = _totals(done); attempt_start_rows = totals['rows']
        if len(done) == count: return _progress(scope, scope_binding['binding_sha256'], len(ids), count, done, started, totals=totals, attempt_start_rows=attempt_start_rows)
        try:
            pre_reason, _ = _resource_reason(resource_baseline)
            if pre_reason:
                return _progress(scope, scope_binding['binding_sha256'], len(ids), count, done, started, pre_reason, totals=totals, attempt_start_rows=attempt_start_rows)
            data.open_vectors()
            indexes = tiled.load_indexes(data, index_out, threads=1)
        except BaseException as exc:
            _record_failure(scope, scope_binding['binding_sha256'], done, exc,
                            'source_or_index_load', _resource_snapshot())
            raise
        _SHARED = (data, indexes)
        previous_term = signal.signal(signal.SIGTERM, _stop_signal)
        previous_int = signal.signal(signal.SIGINT, _stop_signal)
        stop_after = count if limit_chunks is None else limit_chunks
        next_index = 0; pending = {}; paused = None
        try:
            with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork'),
                                        initializer=_worker_init) as executor:
                while next_index < stop_after or pending:
                    while next_index < stop_after and len(pending) < 2 * workers and not _STOP and paused is None:
                        if next_index in done:
                            next_index += 1; continue
                        reason, _ = _resource_reason(resource_baseline)
                        if reason:
                            paused = reason; break
                        start = next_index * chunk_size; stop = min(start + chunk_size, len(ids))
                        selected = np.asarray(ids[start:stop], np.int64)
                        rows = np.searchsorted(data.ids, selected)
                        if np.any(rows >= data.n) or not np.array_equal(data.ids[rows], selected):
                            raise ValueError('Scope query IDs absent from anchor roster')
                        task = (next_index, start, stop, rows, selected, scope, scope_sha, chunk_size)
                        pending[executor.submit(_search_chunk, task)] = next_index
                        next_index += 1
                    if not pending: break
                    ready, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                    for future in ready:
                        index = pending.pop(future)
                        marker = future.result()  # dead worker/error raises; no replacement loop
                        done[index] = marker
                        for key in totals: totals[key] += marker[key]
                        _progress(scope, scope_binding['binding_sha256'], len(ids), count, done, started, totals=totals, attempt_start_rows=attempt_start_rows)
                    if paused or _STOP:
                        # Drain only the already admitted bounded work.
                        if not pending: break
                reason = 'signal' if _STOP else paused
                if limit_chunks is not None and len(done) < count and reason is None:
                    reason = 'limit_chunks'
                return _progress(scope, scope_binding['binding_sha256'], len(ids), count, done, started, reason, totals=totals, attempt_start_rows=attempt_start_rows)
        except BaseException as exc:
            _record_failure(scope, scope_binding['binding_sha256'], done, exc,
                            'search_or_persistence', _resource_snapshot())
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_term); signal.signal(signal.SIGINT, previous_int)
            _SHARED = None


def status(out=DEFAULT_OUT, mode='full', root=DEFAULT_ROOT, index_out=DEFAULT_INDEX):
    """Read-only verification; never replace the live run's progress/ETA."""
    data, binding = _checked_binding(root, index_out, out)
    scope, ids, scope_binding = _scope(out, binding, data, mode, index_out, create=False)
    count = math.ceil(len(ids) / binding['query_chunk_size'])
    done = {}
    scope_sha = _sha(scope / 'scope.json')
    for index in range(count):
        m = _valid_chunk(scope, index, ids, scope_sha, binding['query_chunk_size'])
        if m: done[index] = m
    totals = _totals(done)
    return {'schema': 'national_a_catalogue_verified_status/1',
            'binding_sha256': scope_binding['binding_sha256'],
            'complete': totals['rows'] == len(ids) and len(done) == count,
            'rows_completed': totals['rows'], 'target_rows': len(ids),
            'chunks_completed': len(done), 'target_chunks': count,
            'context500_queries_completed': totals['context500_queries'],
            'applicable_searches_completed': totals['applicable_searches'],
            'raw_shortfalls': totals['raw_shortfalls'],
            'diverse_shortfalls': totals['diverse_shortfalls']}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'smoke', 'run', 'status'))
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--index-out', type=Path, default=DEFAULT_INDEX)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--chunk-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit-chunks', type=int)
    p.add_argument('--scope', choices=('full', 'smoke'), default='full')
    args = p.parse_args(argv)
    if args.stage == 'prepare': result = prepare(args.root, args.index_out, args.output, args.chunk_size)
    elif args.stage in ('run', 'smoke'):
        result = run('smoke' if args.stage == 'smoke' else 'full', root=args.root,
                     index_out=args.index_out, out=args.output, workers=args.workers,
                     limit_chunks=args.limit_chunks)
    else: result = status(args.output, args.scope, args.root, args.index_out)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
