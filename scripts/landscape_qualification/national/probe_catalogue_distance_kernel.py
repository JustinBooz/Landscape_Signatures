"""Bounded Package A float64 distance-kernel feasibility probe, never a retrieval test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231')
OUT = ROOT / 'catalogue_20270101/acceleration_probe_20270101'
N = 32768
DIM = 2112
BLOCKS = (128, 512, 2048, 8192)
META_LIMIT = 512 * 1024**2
FEATURE_LIMIT = 2 * 1024**3
HOST_LIMIT = 3 * 1024**3
GPU_LIMIT = 3 * 1024**3


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def identity(path):
    st = path.stat()
    return {'path': str(path), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def register():
    panel = ROOT / 'tiled_20261231/panels.json'
    anchors_path = ROOT / 'materialized/anchors.npy'
    rows_path = ROOT / 'materialized/anchor_rows.npy'
    bank_ids_path = ROOT / 'materialized/bank_ids.npy'
    bank = ROOT / 'materialized/bank.npy'
    means = ROOT / 'descriptive_20261231/means_500.npy'
    bindings = [ROOT / 'materialized/binding.json', ROOT / 'descriptive_20261231/binding.json']
    for path in [panel, anchors_path, rows_path, bank_ids_path, bank, means, *bindings]:
        if not path.is_file():
            raise FileNotFoundError(path)
    meta_bytes = sum(p.stat().st_size for p in [panel, anchors_path, rows_path, bank_ids_path, *bindings])
    if meta_bytes > META_LIMIT:
        raise RuntimeError('Metadata source bytes exceed registration allowance')
    p = json.loads(panel.read_text())
    anchors = np.load(anchors_path, mmap_mode='r', allow_pickle=False)
    if anchors.ndim != 1 or anchors.dtype != np.int64:
        raise ValueError('Anchor roster mismatch')
    query_ids = list(map(int, p['fresh_ids'][:8]))
    query_rows = np.searchsorted(anchors, np.asarray(query_ids, np.int64))
    if len(query_ids) != 8 or not np.array_equal(anchors[query_rows], query_ids):
        raise ValueError('Frozen query IDs absent')
    # Exactly N equally spaced local anchors. Context uses the same centers, then
    # replaces unsupported centers with the first subsequent unchosen supported row.
    # Availability is checked only after this registration is durable.
    centers = ((np.arange(N, dtype=np.int64) * len(anchors) + len(anchors) // 2) // N)
    if len(np.unique(centers)) != N:
        raise ValueError('Sampling centers collide')
    source = {str(pth): identity(pth) for pth in [panel, anchors_path, rows_path, bank_ids_path, bank, means, *bindings]}
    reg = {'schema': 'national_a_distance_kernel_probe_registration/1',
           'question': 'Same-precision exact-distance block and local GPU kernel feasibility only',
           'selection': 'first eight fresh_ids in frozen panel order; 32768 evenly spaced attached anchor row centers; context unsupported centers advance to first unused supported row, without wrapping',
           'query_ids': query_ids, 'query_rows': query_rows.astype(int).tolist(),
           'local_reference_rows': centers.astype(int).tolist(),
           'context_reference_rule': 'advance unsupported center to first subsequent unused supported row',
           'channels': ['local', 'context500'], 'axes': DIM,
           'blocks': list(BLOCKS), 'passes': 3, 'thread_limit': 1,
           'gpu': 'cuda:1, float64 only; defer if busy',
           'parity': 'max absolute distance error <=1e-10 and identical ordered top-eight capture IDs',
           'budgets': {'metadata_source_bytes': META_LIMIT, 'feature_logical_bytes': FEATURE_LIMIT,
                       'host_ram_bytes': HOST_LIMIT, 'gpu_vram_bytes': GPU_LIMIT,
                       'elapsed_seconds': 480},
           'metadata_stat_bytes': meta_bytes, 'source_identity': source,
           'panel_sha256': sha(panel),
           'binding_sha256': {str(x): sha(x) for x in bindings}}
    write_json(OUT / 'registration.json', reg)
    return reg


def gpu_free():
    try:
        text = subprocess.check_output(['nvidia-smi', '-i', '1', '--query-gpu=memory.free,utilization.gpu',
                                        '--format=csv,noheader,nounits'], text=True, timeout=5).strip()
        free_mib, util = [int(x.strip()) for x in text.split(',')]
        return free_mib, util
    except Exception:
        return 0, 100


def cpu_dist(q, refs, block):
    out = np.empty(len(refs), np.float64)
    for a in range(0, len(refs), block):
        part = np.asarray(refs[a:a + block], np.float64)
        diff = part - np.asarray(q, np.float64)[None, :]
        out[a:a + len(part)] = np.sqrt(np.einsum('ij,ij->i', diff, diff, optimize=True))
    return out


def top_ids(dist, ids):
    return ids[np.lexsort((ids, dist))[:8]].astype(int).tolist()


def run():
    reg_path = OUT / 'registration.json'
    if not reg_path.exists():
        raise RuntimeError('Register before reading features')
    reg = json.loads(reg_path.read_text())
    if reg.get('schema') != 'national_a_distance_kernel_probe_registration/1':
        raise ValueError('Registration differs')
    for path, expected in reg['source_identity'].items():
        if identity(Path(path)) != expected:
            raise ValueError('Source identity changed: ' + path)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)
    anchors = np.load(ROOT / 'materialized/anchors.npy', mmap_mode='r', allow_pickle=False)
    bank_ids = np.load(ROOT / 'materialized/bank_ids.npy', mmap_mode='r', allow_pickle=False)
    selected = np.asarray(reg['local_reference_rows'], np.int64)
    needed = np.unique(np.concatenate((selected, np.asarray(reg['query_rows'], np.int64))))
    positions = np.searchsorted(bank_ids, anchors[needed])
    if np.any(positions >= len(bank_ids)) or not np.array_equal(bank_ids[positions], anchors[needed]):
        raise ValueError('Anchor-to-bank mapping differs')
    bank_rows = np.searchsorted(bank_ids, anchors)
    bank = np.load(ROOT / 'materialized/bank.npy', mmap_mode='r', allow_pickle=False)
    means = np.load(ROOT / 'descriptive_20261231/means_500.npy', mmap_mode='r', allow_pickle=False)
    if bank.dtype != np.float32 or bank.shape[1] != DIM or means.dtype != np.float64 or means.shape != (len(anchors), DIM):
        raise ValueError('Source precision/shape differs')
    qrows = np.asarray(reg['query_rows'], np.int64)
    local_rows = np.asarray(reg['local_reference_rows'], np.int64)
    start_all = time.monotonic()
    measured_bytes = 0
    result = {'schema': 'national_a_distance_kernel_probe_results/1',
              'registration_sha256': sha(reg_path), 'channels': {},
              'gpu_device': 'NVIDIA GeForce RTX 4090 / cuda:1', 'gpu_deferred': False,
              'metadata_source_bytes': reg['metadata_stat_bytes'],
              'limits': reg['budgets']}
    for channel in ('local', 'context500'):
        if channel == 'local':
            ref_rows = local_rows
            q = np.asarray(bank[bank_rows[qrows]], np.float64)
            refs = np.asarray(bank[bank_rows[ref_rows]], np.float64)
            measured_bytes += int((len(ref_rows) + len(qrows)) * DIM * 4)
        else:
            # Read only selected 2112-dimensional rows. Missing context is NaN;
            # advance deterministically to the next unused supported anchor.
            ref_rows = local_rows.copy()
            chosen = set()
            replacement_count = 0
            measured_bytes += len(ref_rows) * DIM * 8  # initial support checks
            for i, row in enumerate(ref_rows):
                row = int(row)
                while row in chosen or not np.isfinite(means[row]).all():
                    row += 1
                    measured_bytes += DIM * 8
                    if row >= len(anchors):
                        raise RuntimeError('Context replacement exhausted roster')
                    replacement_count += 1
                ref_rows[i] = row
                chosen.add(row)
            q = np.asarray(means[qrows], np.float64)
            refs = np.asarray(means[ref_rows], np.float64)
            measured_bytes += int((len(ref_rows) + len(qrows)) * DIM * 8)
            if not np.isfinite(q).all():
                raise ValueError('Frozen fresh query missing context')
        if measured_bytes > FEATURE_LIMIT:
            raise RuntimeError('Feature read budget exceeded')
        if refs.nbytes + q.nbytes > HOST_LIMIT:
            raise RuntimeError('Host memory allowance exceeded')
        ids = np.asarray(anchors[ref_rows], np.int64)
        reference = [cpu_dist(one, refs, 2048) for one in q]
        c = {'reference_rows': len(ref_rows), 'reference_ids_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
             'reference_row_sha256': hashlib.sha256(ref_rows.tobytes()).hexdigest(),
             'query_ids': reg['query_ids'], 'reference_source_dtype': 'float32' if channel == 'local' else 'float64',
             'timings_seconds': {str(x): [] for x in BLOCKS}, 'max_abs_error': {},
             'top8_equal': {}, 'gpu_h2d_seconds': [], 'gpu_resident_seconds': []}
        if channel == 'context500': c['replacement_count'] = replacement_count
        for p in range(3):
            for block in BLOCKS[p:] + BLOCKS[:p]:
                t0 = time.perf_counter()
                observed = [cpu_dist(one, refs, block) for one in q]
                c['timings_seconds'][str(block)].append(time.perf_counter() - t0)
                err = max(float(np.max(np.abs(x-y))) for x,y in zip(reference, observed))
                ok = all(top_ids(x, ids) == top_ids(y, ids) for x,y in zip(reference, observed))
                c['max_abs_error'][str(block)] = max(err, c['max_abs_error'].get(str(block), 0.0))
                c['top8_equal'][str(block)] = bool(ok and c['top8_equal'].get(str(block), True))
            free_mib, util = gpu_free()
            if free_mib < 6144 or util > 50 or not torch.cuda.is_available() or torch.cuda.device_count() <= 1:
                result['gpu_deferred'] = True
                c.setdefault('gpu_defer_observation', []).append({'free_mib': free_mib, 'util_percent': util})
            else:
                device = torch.device('cuda:1')
                torch.cuda.set_device(device)
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                r_gpu = torch.from_numpy(refs).to(device=device, dtype=torch.float64)
                q_gpu = torch.from_numpy(q).to(device=device, dtype=torch.float64)
                torch.cuda.synchronize(device)
                c['gpu_h2d_seconds'].append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                got = []
                for one in q_gpu:
                    pieces = []
                    for a in range(0, len(r_gpu), 8192):
                        diff = r_gpu[a:a+8192] - one
                        pieces.append(torch.sqrt(torch.sum(diff * diff, dim=1)).cpu().numpy())
                    got.append(np.concatenate(pieces))
                torch.cuda.synchronize(device)
                c['gpu_resident_seconds'].append(time.perf_counter() - t0)
                peak = int(torch.cuda.max_memory_allocated(device))
                c['gpu_peak_allocated_bytes'] = max(peak, c.get('gpu_peak_allocated_bytes', 0))
                if peak > GPU_LIMIT: raise RuntimeError('GPU VRAM allowance exceeded')
                err = max(float(np.max(np.abs(x-y))) for x,y in zip(reference, got))
                ok = all(top_ids(x, ids) == top_ids(y, ids) for x,y in zip(reference, got))
                c['max_abs_error']['gpu_float64'] = max(err, c['max_abs_error'].get('gpu_float64', 0.0))
                c['top8_equal']['gpu_float64'] = bool(ok and c['top8_equal'].get('gpu_float64', True))
                del r_gpu, q_gpu
                torch.cuda.empty_cache()
            if time.monotonic() - start_all > 480:
                raise RuntimeError('Elapsed experiment allowance exceeded')
        c['parity_passed'] = all(v <= 1e-10 for v in c['max_abs_error'].values()) and all(c['top8_equal'].values())
        result['channels'][channel] = c
        del refs, q, reference
    result['feature_logical_bytes'] = measured_bytes
    result['elapsed_seconds'] = time.monotonic() - start_all
    result['parity_passed'] = all(x['parity_passed'] for x in result['channels'].values())
    write_json(OUT / 'results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('register','run'))
    args = parser.parse_args()
    print(json.dumps(register() if args.stage == 'register' else run(), default=str))
