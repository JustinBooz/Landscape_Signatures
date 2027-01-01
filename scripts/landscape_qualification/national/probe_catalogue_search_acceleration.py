"""Bounded full-search timing/parity probe for unchanged Package A populations."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

import national_a_tiled_retrieval as tiled

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231')
INDEX = ROOT / 'tiled_20261231'
OUT = ROOT / 'catalogue_20270101/search_acceleration_20270101'
CAMPAIGN_ELAPSED = 900
CAMPAIGN_FEATURE = 500 * 1024**3
MAX_RSS_KIB = 64 * 1024**3 // 1024
MIN_AVAILABLE = 16 * 1024**3
MAX_GPU = 2 * 1024**3
METHODS = ('baseline_open', 'gather128', 'kernel128', 'gpu_float64', 'baseline_close')
PHASES = ('boundary_exact_seconds', 'small_exact_seconds', 'ann_and_rerank_seconds',
          'fallback_exact_seconds', 'global_rerank_seconds')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def identity(path):
    st = Path(path).stat()
    return {'path': str(path), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def rss():
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    current = None
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            current = int(line.split()[1]); break
    return {'current_kib': current, 'peak_kib': peak}


def proc_io():
    d = {}
    for line in Path('/proc/self/io').read_text().splitlines():
        k, v = line.split(':', 1)
        d[k] = int(v)
    return d


def mem_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def gpu_free():
    try:
        result = subprocess.check_output(['nvidia-smi', '-i', '1',
            '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
            text=True, timeout=5).strip()
        return tuple(int(x.strip()) for x in result.split(','))
    except Exception:
        return 0, 100


def register():
    archive = json.loads((OUT / 'attempt1_archive.json').read_text())
    prior_elapsed = float(archive['elapsed_seconds'])
    prior_reads = int(archive['logical_index_plus_vector_bytes'])
    remaining_elapsed = CAMPAIGN_ELAPSED - prior_elapsed
    remaining_reads = CAMPAIGN_FEATURE - prior_reads
    if remaining_elapsed <= 0 or remaining_reads <= 0:
        raise RuntimeError('No cumulative allowance remains')
    panel_path = INDEX / 'panels.json'
    manifest_path = INDEX / 'indexes.json'
    panel = json.loads(panel_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if len(panel['fresh_ids']) != 192 or len(panel['zero_ids']) != 16:
        raise ValueError('Frozen panel lengths differ')
    expected = [f'source{s}_{v}' for s in range(4) for v in ('low', 'high')]
    if any(panel['fresh_strata'][key]['selected'] != 24 for key in expected):
        raise ValueError('Expected 24 contiguous IDs per fresh stratum')
    fresh = [int(panel['fresh_ids'][24 * i]) for i in range(8)]
    zero = [int(panel['zero_ids'][4 * i]) for i in range(4)]
    if len(set(fresh + zero)) != 12:
        raise ValueError('Probe query IDs overlap')
    sources = [panel_path, manifest_path,
        ROOT / 'materialized/binding.json', ROOT / 'descriptive_20261231/binding.json',
        ROOT / 'materialized/anchors.npy', ROOT / 'materialized/bank_ids.npy',
        ROOT / 'materialized/bank.npy', ROOT / 'descriptive_20261231/means_500.npy',
        Path(tiled.__file__), Path(tiled.old.__file__), Path(__file__)]
    index_paths = []
    for rec in manifest['records']:
        path = tiled.tile_path(INDEX, rec['channel'], rec['family'], rec['tile'])
        if path.stat().st_size != rec['index_bytes']:
            raise ValueError('Index size differs: ' + str(path))
        index_paths.append(path)
    sources += index_paths
    source_sizes = {str(p): identity(p) for p in sources}
    index_bytes = sum(p.stat().st_size for p in index_paths)
    reg = {'schema': 'national_a_full_search_acceleration_registration/1',
           'population': 'unchanged attached national A local and supported context500 reference populations',
           'query_selection': 'first of each 24-ID contiguous fresh source/support stratum (source 0..3 low/high), then first zero-context ID per source',
           'query_ids': fresh + zero, 'fresh_query_ids': fresh, 'zero_query_ids': zero,
           'channels': ['local', 'context500 if supported'], 'target_families': list(tiled.FAMILIES),
           'expected_searches_per_method': 8 * 2 * 3 + 4 * 1 * 3,
           'methods_order': list(METHODS),
           'method_description': {'baseline_open': 'qualified search_one, exact tile gather block 2048',
               'gather128': 'same exact_tile, only gather/filter block 128',
               'kernel128': 'same gather/filter block 2048, exact_distances internally split into 128-row arithmetic calls',
               'gpu_float64': 'same gather/filter block 2048, exact_distances via torch float64 cuda:1 with H2D/D2H on every call, no reference cache',
               'baseline_close': 'qualified search_one restored'},
           'precision': 'all 2112 source coordinates; local float32 and context float64 sources; final float64 L2; no TF32/float32 computation',
           'parity': 'identical raw/diverse ordered capture IDs, counts and shortfalls; max final L2 absolute error <=1e-10',
           'attempt': 2, 'attempt1_archive_sha256': sha(OUT / 'attempt1_archive.json'),
           'attempt1_status': archive['status'], 'attempt1_elapsed_seconds': prior_elapsed,
           'attempt1_logical_index_plus_vector_bytes': prior_reads,
           'limits': {'one_numerical_cpu_thread': True, 'max_elapsed_seconds': remaining_elapsed,
                      'max_total_rss_kib': MAX_RSS_KIB, 'max_gpu_allocated_bytes': MAX_GPU,
                      'max_logical_feature_bytes': remaining_reads,
                      'min_mem_available_bytes': MIN_AVAILABLE,
                      'max_output_bytes': 20 * 1024**2},
           'source_identity': source_sizes, 'index_count': len(index_paths),
           'index_total_bytes': index_bytes, 'index_load_estimated_logical_bytes': 2 * index_bytes,
           'panel_sha256': sha(panel_path), 'manifest_sha256': sha(manifest_path),
           'binding_sha256': {str(p): sha(p) for p in sources[2:4]}}
    atomic_json(OUT / 'registration.json', reg)
    return reg


def kernel128(original, q, refs):
    if len(refs) <= 128:
        return original(q, refs)
    return np.concatenate([original(q, refs[i:i+128]) for i in range(0, len(refs), 128)])


def gpu_kernel(torch, q, refs, monitor):
    dev = torch.device('cuda:1')
    # Each call transfers both query and references; no persistent feature cache.
    q_host = np.ascontiguousarray(np.asarray(q, np.float64))
    r_host = np.ascontiguousarray(np.asarray(refs, np.float64))
    tq = torch.from_numpy(q_host).to(dev, dtype=torch.float64)
    tr = torch.from_numpy(r_host).to(dev, dtype=torch.float64)
    diff = tr - tq[None, :]
    out = torch.sqrt(torch.sum(diff * diff, dim=1)).cpu().numpy()
    torch.cuda.synchronize(dev)
    monitor['gpu_peak_allocated_bytes'] = max(monitor['gpu_peak_allocated_bytes'],
                                               int(torch.cuda.max_memory_allocated(dev)))
    if monitor['gpu_peak_allocated_bytes'] > MAX_GPU:
        raise RuntimeError('GPU allocation allowance exceeded')
    return out


def run():
    reg_path = OUT / 'registration.json'
    reg = json.loads(reg_path.read_text())
    if reg.get('schema') != 'national_a_full_search_acceleration_registration/1':
        raise ValueError('Missing registered probe')
    for path, expected in reg['source_identity'].items():
        if identity(path) != expected:
            raise ValueError('Source identity changed: ' + path)
    if mem_available() < MIN_AVAILABLE:
        raise MemoryError('System availability below 16 GiB before retry')
    import threadpoolctl
    threadpoolctl.threadpool_limits(limits=1)
    start_all = time.monotonic()
    initial_io = proc_io()
    monitor = {'vector_logical_bytes': 0, 'gpu_peak_allocated_bytes': 0,
               'mem_available_min_bytes': mem_available()}
    load_t0 = time.monotonic()
    data = tiled.Data(ROOT, vectors=True)
    metadata_seconds = time.monotonic() - load_t0
    if rss()['peak_kib'] > MAX_RSS_KIB:
        raise RuntimeError('RSS allowance exceeded after metadata')
    load_t0 = time.monotonic()
    indexes = tiled.load_indexes(data, INDEX, threads=1)
    index_seconds = time.monotonic() - load_t0
    if rss()['peak_kib'] > MAX_RSS_KIB:
        raise RuntimeError('RSS allowance exceeded after indexes')
    original_vector = data.vector
    original_exact = tiled.old.exact_distances
    original_tile = tiled._exact_tile
    def counted_vector(channel, rows):
        count = len(np.asarray(rows))
        monitor['vector_logical_bytes'] += count * tiled.DIM * (4 if channel == 'local' else 8)
        if monitor['vector_logical_bytes'] + 2 * reg['index_total_bytes'] > reg['limits']['max_logical_feature_bytes']:
            raise RuntimeError('Cumulative logical feature/index read allowance exceeded')
        return original_vector(channel, rows)
    data.vector = counted_vector
    query_ids = np.asarray(reg['query_ids'], np.int64)
    rows = np.searchsorted(data.ids, query_ids)
    if np.any(rows >= data.n) or not np.array_equal(data.ids[rows], query_ids):
        raise ValueError('Probe query IDs absent')
    if not data.support[rows[:8]].all() or data.support[rows[8:]].any():
        raise ValueError('Registered query context support differs')
    result = {'schema': 'national_a_full_search_acceleration_results/1',
              'registration_sha256': sha(reg_path), 'metadata_load_seconds': metadata_seconds,
              'index_load_seconds': index_seconds, 'index_logical_bytes_estimate': 2 * reg['index_total_bytes'],
              'index_load_note': 'load_indexes hashes each index then FAISS reads it; nominal two complete file reads',
              'methods': {}, 'gpu_deferred': False, 'status': 'running',
              'attempt1_archive_sha256': reg['attempt1_archive_sha256'],
              'attempt1_elapsed_seconds': reg['attempt1_elapsed_seconds'],
              'attempt1_logical_index_plus_vector_bytes': reg['attempt1_logical_index_plus_vector_bytes']}
    baseline = None
    try:
        for method in METHODS:
            if time.monotonic() - start_all >= reg['limits']['max_elapsed_seconds']:
                result['status'] = 'partial_time_limit'; break
            if rss()['peak_kib'] > MAX_RSS_KIB:
                result['status'] = 'partial_rss_limit'; break
            monitor['mem_available_min_bytes'] = min(monitor['mem_available_min_bytes'], mem_available())
            if monitor['mem_available_min_bytes'] < MIN_AVAILABLE:
                result['status'] = 'partial_system_memory_limit'; break
            tiled.old.exact_distances = original_exact
            tiled._exact_tile = original_tile
            if method == 'gather128':
                def tile128(data_, query, channel, tile_rows, *, block=2048):
                    return original_tile(data_, query, channel, tile_rows, block=128)
                tiled._exact_tile = tile128
            elif method == 'kernel128':
                tiled.old.exact_distances = lambda q, refs: kernel128(original_exact, q, refs)
            elif method == 'gpu_float64':
                free_mib, util = gpu_free()
                result['gpu_precheck'] = {'free_mib': free_mib, 'util_percent': util}
                if free_mib < 4096 or util > 50:
                    result['gpu_deferred'] = True
                    result['methods'][method] = {'status': 'deferred_gpu_busy'}
                    continue
                import torch
                if not torch.cuda.is_available() or torch.cuda.device_count() <= 1:
                    result['gpu_deferred'] = True
                    result['methods'][method] = {'status': 'deferred_gpu_unavailable'}
                    continue
                torch.set_num_threads(1)
                torch.cuda.set_device(1)
                torch.cuda.reset_peak_memory_stats(1)
                tiled.old.exact_distances = lambda q, refs: gpu_kernel(torch, q, refs, monitor)
            phase = {k: 0.0 for k in PHASES}
            matches = []
            method_t0 = time.monotonic()
            io0 = proc_io()
            before = monitor['vector_logical_bytes']
            for i, row in enumerate(rows):
                channels = ('local', 'context500') if i < 8 else ('local',)
                for channel in channels:
                    for family in range(3):
                        t0 = time.monotonic()
                        found = tiled.search_one(data, int(row), channel, family, indexes)
                        q = data.vector(channel, [row])[0]
                        entry = {'query_id': int(data.ids[row]), 'channel': channel,
                                 'family': tiled.FAMILIES[family],
                                 'raw_ids': data.ids[found['raw']].astype(int).tolist(),
                                 'diverse_ids': data.ids[found['diverse']].astype(int).tolist(),
                                 'raw_l2': tiled.old.exact_distances(q, data.vector(channel, found['raw'])).tolist(),
                                 'diverse_l2': tiled.old.exact_distances(q, data.vector(channel, found['diverse'])).tolist(),
                                 'raw_shortfall': found['raw_shortfall'],
                                 'diversity_shortfall': found['diversity_shortfall'],
                                 'candidate_count': found['candidate_count']}
                        matches.append(entry)
                        for k in PHASES: phase[k] += float(found[k])
                        monitor['mem_available_min_bytes'] = min(monitor['mem_available_min_bytes'], mem_available())
                        if time.monotonic() - start_all >= reg['limits']['max_elapsed_seconds']:
                            raise TimeoutError('Elapsed allowance reached within method')
                        if rss()['peak_kib'] > MAX_RSS_KIB:
                            raise MemoryError('RSS allowance reached within method')
                        if monitor['mem_available_min_bytes'] < MIN_AVAILABLE:
                            raise MemoryError('System availability below 16 GiB within method')
            elapsed = time.monotonic() - method_t0
            parity = {'ids_counts_shortfalls_equal': True, 'max_final_l2_abs_error': 0.0}
            if baseline is None:
                baseline = matches
            else:
                if len(matches) != len(baseline):
                    raise ValueError('Search count differs')
                for a, b in zip(matches, baseline):
                    for key in ('query_id','channel','family','raw_ids','diverse_ids',
                                'raw_shortfall','diversity_shortfall','candidate_count'):
                        if a[key] != b[key]: parity['ids_counts_shortfalls_equal'] = False
                    for key in ('raw_l2','diverse_l2'):
                        if len(a[key]) != len(b[key]): parity['ids_counts_shortfalls_equal'] = False
                        else:
                            parity['max_final_l2_abs_error'] = max(parity['max_final_l2_abs_error'],
                                max((abs(x-y) for x,y in zip(a[key],b[key])), default=0.0))
            m = {'status': 'complete', 'searches': len(matches), 'wall_seconds': elapsed,
                 'phase_worker_seconds': phase, 'vector_logical_bytes': monitor['vector_logical_bytes'] - before,
                 'rss': rss(), 'proc_io_before': io0, 'proc_io_after': proc_io(), 'parity': parity,
                 'matches': matches}
            result['methods'][method] = m
            result['gpu_peak_allocated_bytes'] = monitor['gpu_peak_allocated_bytes']
            result['vector_logical_bytes'] = monitor['vector_logical_bytes']
            result['total_logical_index_plus_vector_bytes'] = 2 * reg['index_total_bytes'] + monitor['vector_logical_bytes']
            result['elapsed_seconds'] = time.monotonic() - start_all
            result['cumulative_elapsed_seconds'] = reg['attempt1_elapsed_seconds'] + result['elapsed_seconds']
            result['cumulative_logical_index_plus_vector_bytes'] = reg['attempt1_logical_index_plus_vector_bytes'] + result['total_logical_index_plus_vector_bytes']
            result['mem_available_min_bytes'] = monitor['mem_available_min_bytes']
            atomic_json(OUT / 'results.json', result)
        if result['status'] == 'running': result['status'] = 'complete'
    except Exception as exc:
        result['status'] = 'partial_error'
        result['error'] = repr(exc)
    finally:
        tiled.old.exact_distances = original_exact
        tiled._exact_tile = original_tile
        result['vector_logical_bytes'] = monitor['vector_logical_bytes']
        result['total_logical_index_plus_vector_bytes'] = 2 * reg['index_total_bytes'] + monitor['vector_logical_bytes']
        result['gpu_peak_allocated_bytes'] = monitor['gpu_peak_allocated_bytes']
        result['rss_final'] = rss()
        result['proc_io_start'] = initial_io
        result['proc_io_end'] = proc_io()
        result['elapsed_seconds'] = time.monotonic() - start_all
        result['cumulative_elapsed_seconds'] = reg['attempt1_elapsed_seconds'] + result['elapsed_seconds']
        result['cumulative_logical_index_plus_vector_bytes'] = reg['attempt1_logical_index_plus_vector_bytes'] + result['total_logical_index_plus_vector_bytes']
        result['mem_available_min_bytes'] = monitor['mem_available_min_bytes']
        atomic_json(OUT / 'results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('register', 'run'))
    args = parser.parse_args()
    print(json.dumps(register() if args.stage == 'register' else run(), default=str))
