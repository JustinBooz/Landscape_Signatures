#!/usr/bin/env python3
"""Finish the frozen 48-capture national heading scores from saved visual features.

This is a checkpoint wrapper around panorama_family_heading_panel.score's exact
CPU numerical route. It never runs a visual model or changes the national mask.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from panorama_family_heading_panel import OUT as PANEL, ROLLS, ROOT, bind, sha

sys.path[:0] = [str(ROOT / 'scripts/landscape_index'), str(ROOT / 'graph_pipeline'),
                str(ROOT / 'scripts/one_off'), str(ROOT / 'scripts/archive_ingestion')]
import unseen as U
from interrogation.sae import encode_csr
from extract_vitl_patch_stream import dequantize_np
from scipy import sparse

FEATURES = PANEL / 'full_12_quartets'
PARTIAL = PANEL / 'national_scores.json'
STOP = PANEL / 'national_score_stop.json'
DEST = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_B_20261230/hq_scoring')
EXPECTED_MANIFEST_SHA = 'c3601c584946dea810e70d735a57e5c4cd36f7120f3afbc0dbd8483435dd7744'
EXPECTED_RUN_SHA = 'f07330a6f326fa08b006949b00c6997a3cf3790f32f090ea7fe78447e76a1c08'
EXPECTED_PARTIAL_SHA = 'd8e417559d2f8a211ef6174c14fd19dd486e67d6ae432cdf785fd226ec109dc5'
TOL = 1e-6
MIN_FREE_BYTES = 40 * 1024**3
MAX_SOURCE_READ_BYTES = 4 * 1024**2
MAX_FEATURE_READ_BYTES = 16 * 1024**3
MAX_OUTPUT_BYTES = 2 * 1024**3


def atomic_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_disk() -> None:
    if shutil.disk_usage(DEST.parent).free < MIN_FREE_BYTES:
        raise RuntimeError('EXTERNAL_2 free space below the declared 40 GiB floor')


def same_original(original: list[dict], actual: list[dict]) -> dict:
    if len(original) != len(ROLLS) or len(actual) != len(ROLLS):
        raise ValueError('Original capture has wrong roll count')
    errors = []
    for old, new in zip(original, actual):
        for field in ('roll_px', 'status', 'support', 'n_usable', 'source_feature_sha256', 'code_csr'):
            if old[field] != new[field]:
                raise ValueError(f'Original row changed in {field} at roll {old["roll_px"]}')
        if old['scores'] is None or new['scores'] is None:
            if old['scores'] != new['scores']:
                raise ValueError('Original unsupported row changed')
            continue
        a = np.asarray(old['scores'], np.float64)
        b = np.asarray(new['scores'], np.float64)
        if a.shape != (2112,) or b.shape != (2112,) or not np.isfinite(b).all():
            raise ValueError('Original national profile shape/finite check failed')
        error = float(np.max(np.abs(a - b)))
        allowed = TOL * max(1.0, float(np.max(np.abs(a))))
        if error > allowed:
            raise ValueError(f'Original score parity failed at roll {old["roll_px"]}: {error} > {allowed}')
        errors.append({'roll_px': old['roll_px'], 'max_abs_error': error, 'allowed': allowed})
    return {'score_tolerance_rule': '1e-6 * max(1, max absolute original score) per roll',
            'exact_fields': ['roll_px', 'status', 'support', 'n_usable', 'source_feature_sha256', 'code_csr'],
            'rows': errors}


def score_capture(key: str, side: dict, params: dict, bound: dict) -> list[dict]:
    feat = FEATURES / (sha(key.encode())[:24] + '.npz')
    with np.load(feat, allow_pickle=False) as z:
        q = z['region_q']
        s = z['region_s']
        norms = z['region_norm']
    if q.shape[:2] != (5, 64) or s.shape[:2] != (5, 64) or norms.shape != (5, 64):
        raise ValueError('Saved regional feature geometry changed')
    rows = []
    for i, roll in enumerate(ROLLS):
        tokens = dequantize_np(q[i], s[i])
        unit = tokens / np.maximum(np.linalg.norm(tokens, axis=1, keepdims=True), 1e-6)
        code = encode_csr(params, iter([unit]), 64)
        code.data = code.data.astype(np.float16).astype(np.float32)
        result = U.score_codes(code, norms[i], bound)
        if result['status'] not in ('complete', 'unsupported'):
            raise ValueError('Invalid national score status')
        scores = result.get('scores')
        if result['status'] == 'complete' and (scores is None or len(scores) != 2112 or
                                               not np.isfinite(np.asarray(scores)).all()):
            raise ValueError('Nonfinite or incomplete national score')
        if result['status'] == 'unsupported' and scores is not None:
            raise ValueError('Unsupported row has national scores')
        rows.append({'roll_px': roll, 'status': result['status'], 'scores': scores,
                     'support': result['support'], 'n_usable': result['n_usable'],
                     'code_csr': {'indptr': code.indptr.tolist(), 'indices': code.indices.tolist(),
                                  'data': code.data.tolist()},
                     'source_feature_sha256': side['feature_sha256']})
    return rows


def process_capture(task: tuple[str, dict, str, dict]) -> tuple[str, dict]:
    """One capture per process, with the same five serial roll operations."""
    key, side, side_hash, bound = task
    torch.set_num_threads(2)
    ident = sha(key.encode())[:24]
    feat = FEATURES / (ident + '.npz')
    checkpoint = DEST / 'captures' / (ident + '.json')
    feature_hash = bind(feat)['sha256']
    if feature_hash != side['feature_sha256']:
        raise ValueError(f'Saved visual feature hash changed: {key}')
    t0 = time.monotonic()
    c0 = time.process_time()
    params = torch.load(bound['dictionary']['path'], map_location='cpu', weights_only=True, mmap=True)
    rows = score_capture(key, side, params, bound)
    saved = {'schema': 'broadening_b_hq_capture_v1', 'capture_key': key, 'feature_sha256': feature_hash,
             'sidecar_sha256': side_hash, 'rows': rows,
             'wall_seconds': time.monotonic() - t0, 'cpu_seconds': time.process_time() - c0,
             'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    atomic_json(checkpoint, saved)
    return key, {'checkpoint': bind(checkpoint), 'wall_seconds': saved['wall_seconds'],
                 'cpu_seconds': saved['cpu_seconds'], 'peak_rss_kib': saved['peak_rss_kib'],
                 'feature_sha256': feature_hash}


def main() -> None:
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    manifest_path = PANEL / 'input_manifest.json'
    run_path = FEATURES / 'run.json'
    for path, expected in ((manifest_path, EXPECTED_MANIFEST_SHA),
                           (run_path, EXPECTED_RUN_SHA), (PARTIAL, EXPECTED_PARTIAL_SHA)):
        if bind(path)['sha256'] != expected:
            raise ValueError(f'Frozen binding changed: {path}')
    if sum(p.stat().st_size for p in (Path(__file__), manifest_path, run_path, STOP)) > MAX_SOURCE_READ_BYTES:
        raise ValueError('Declared source read allowance exceeded')
    manifest = json.loads(manifest_path.read_text())
    run = json.loads(run_path.read_text())
    partial = json.loads(PARTIAL.read_text())
    stop = json.loads(STOP.read_text())
    keys = manifest['capture_order']
    if len(keys) != 48 or len(set(keys)) != 48 or manifest['geometry']['roll_px'] != list(ROLLS):
        raise ValueError('Frozen 48-capture, five-roll population changed')
    if len(manifest['items']) != 240 or run['status'] != 'complete' or run['completed_captures'] != 48:
        raise ValueError('Source extraction population incomplete')
    if run['input_manifest']['sha256'] != EXPECTED_MANIFEST_SHA or set(partial['captures']) != set(keys[:3]):
        raise ValueError('Original score/run cohort mismatch')
    if stop['score_sha256'] != EXPECTED_PARTIAL_SHA or stop['complete_roll_rows'] != 15:
        raise ValueError('Partial-score stop receipt changed')
    provenance = U.provenance()
    if provenance != partial['national_provenance']:
        raise ValueError('Frozen national scorer provenance changed')
    bound = provenance['assets']
    check_disk()
    DEST.mkdir(parents=True, exist_ok=True)
    by_key = {key: [] for key in keys}
    for item in manifest['items']:
        if item['capture_key'] not in by_key:
            raise ValueError('Manifest item outside frozen cohort')
        by_key[item['capture_key']].append(item['rgb_sha256'])
    feature_read_bytes = 0
    capture_receipts = {}
    parity = {}
    pending = []
    for idx, key in enumerate(keys):
        check_disk()
        ident = sha(key.encode())[:24]
        feat = FEATURES / (ident + '.npz')
        side_path = FEATURES / (ident + '.json')
        side = json.loads(side_path.read_text())
        if (side['schema'] != 'family_heading_capture_v1' or side['capture_key'] != key or
            side['version_key'] != run['version_key'] or side['roll_px'] != list(ROLLS) or
            side['rgb_sha256_rows'] != by_key[key] or feat.stat().st_size != side['feature_bytes']):
            raise ValueError(f'Saved visual feature binding changed: {key}')
        checkpoint = DEST / 'captures' / (ident + '.json')
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if (saved['capture_key'] != key or saved['feature_sha256'] != side['feature_sha256'] or
                saved['sidecar_sha256'] != bind(side_path)['sha256'] or len(saved['rows']) != 5):
                raise ValueError(f'Checkpoint binding mismatch: {key}')
            rows = saved['rows']
            feature_hash = side['feature_sha256']
            capture_receipts[key] = {'checkpoint': bind(checkpoint),
                                     'wall_seconds': saved['wall_seconds'], 'cpu_seconds': saved['cpu_seconds'],
                                     'peak_rss_kib': saved['peak_rss_kib'], 'feature_sha256': feature_hash}
            if idx < 3:
                parity[key] = same_original(partial['captures'][key], rows)
        else:
            feature_read_bytes += feat.stat().st_size * 2  # SHA verification plus np.load decompression.
            if feature_read_bytes > MAX_FEATURE_READ_BYTES:
                raise RuntimeError('Cumulative saved-array read allowance exceeded')
            pending.append((key, side, bind(side_path)['sha256'], bound))
    # Check the old 15 rows first. Independent captures then use four CPU workers;
    # each worker preserves the original five-roll call sequence and FP64 solve.
    for stage in ([t for t in pending if t[0] in partial['captures']],
                  [t for t in pending if t[0] not in partial['captures']]):
        if not stage:
            continue
        with ProcessPoolExecutor(max_workers=min(4, len(stage)),
                                 mp_context=multiprocessing.get_context('fork')) as pool:
            for key, rec in pool.map(process_capture, stage):
                capture_receipts[key] = rec
                if key in partial['captures']:
                    rows = json.loads(Path(rec['checkpoint']['path']).read_text())['rows']
                    parity[key] = same_original(partial['captures'][key], rows)
                print(json.dumps({'capture_done': len(capture_receipts), 'of': 48, 'key': key,
                                  'wall_seconds': round(time.monotonic() - started_wall, 3)}), flush=True)
    if len(parity) != 3 or len(capture_receipts) != 48:
        raise ValueError('Incomplete frozen population or original parity')
    combined = {'schema': 'family_heading_national_scores_v1',
                'source_run': partial['source_run'], 'source_manifest': partial['source_manifest'],
                'national_provenance': provenance, 'captures': {}}
    for key in keys:
        ident = sha(key.encode())[:24]
        combined['captures'][key] = json.loads((DEST / 'captures' / (ident + '.json')).read_text())['rows']
    score_path = DEST / 'national_scores_complete.json'
    atomic_json(score_path, combined)
    output_bytes = sum(p.stat().st_size for p in (DEST / 'captures').iterdir()) + score_path.stat().st_size
    if output_bytes > MAX_OUTPUT_BYTES:
        raise RuntimeError('Output allowance exceeded')
    prior_receipt_path = DEST / 'score_receipt.json'
    prior_execution = None
    if prior_receipt_path.exists():
        prior = json.loads(prior_receipt_path.read_text())
        if prior.get('status') == 'complete' and prior.get('roll_rows') == 240:
            prior_execution = {k: prior[k] for k in
                               ('wall_seconds', 'parent_cpu_seconds', 'capture_worker_cpu_seconds_sum',
                                'peak_rss_kib', 'worker_peak_rss_kib_max',
                                'saved_array_read_bytes_upper_bound')}
    receipt = {'schema': 'broadening_b_hq_score_receipt_v1', 'status': 'complete',
               'captures': 48, 'roll_rows': 240, 'original_reference_rows_compared': 15,
               'original_parity': parity, 'source_manifest': bind(manifest_path),
               'source_run': bind(run_path), 'source_partial': bind(PARTIAL), 'source_stop': bind(STOP),
               'scorer_source': bind(Path(__file__)), 'national_provenance': provenance,
               'capture_receipts': capture_receipts, 'complete_scores': bind(score_path),
               'wall_seconds': time.monotonic() - started_wall,
               'parent_cpu_seconds': time.process_time() - started_cpu,
               'capture_worker_cpu_seconds_sum': sum(x['cpu_seconds'] for x in capture_receipts.values()),
               'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'saved_array_read_bytes_upper_bound': feature_read_bytes,
               'initial_scoring_execution': prior_execution,
               'output_bytes': output_bytes,
                'worker_peak_rss_kib_max': max(x['peak_rss_kib'] for x in capture_receipts.values()),
                'workers': 4, 'torch_threads_per_worker': 2,
                'cuda_bytes_allocated': 0,
               'note': 'Saved-array bound counts feature-byte SHA and decompression reads; uncached provenance asset hashing is separate. No CUDA scoring or model inference.'}
    atomic_json(DEST / 'score_receipt.json', receipt)
    print(json.dumps({'status': 'complete', 'score': str(score_path),
                      'receipt': str(DEST / 'score_receipt.json')}), flush=True)


def transport_capture(task: tuple[str, dict, dict]) -> tuple[str, dict]:
    """Re-score one 180-degree row after exact four-column region transport."""
    key, raw, bound = task
    torch.set_num_threads(2)
    t0, c0 = time.monotonic(), time.process_time()
    ident = sha(key.encode())[:24]
    side = json.loads((FEATURES / (ident + '.json')).read_text())
    with np.load(FEATURES / (ident + '.npz'), allow_pickle=False) as z:
        norms = z['region_norm'][4]
    if norms.shape != (64,) or side['feature_sha256'] != raw['source_feature_sha256']:
        raise ValueError('180-degree feature/source binding changed')
    csr = raw['code_csr']
    code = sparse.csr_matrix((np.asarray(csr['data'], np.float32),
                              np.asarray(csr['indices'], np.int32),
                              np.asarray(csr['indptr'], np.int64)), shape=(64, 32768))
    if code.nnz != len(csr['data']) or len(raw['scores'] or []) not in (0, 2112):
        raise ValueError('Invalid saved roll180 code or score')
    # Row-major cell j at roll0 corresponds to cell j+4 at the 180-degree roll.
    # Four is its own inverse modulo eight, so direction is unambiguous here.
    order = np.roll(np.arange(64).reshape(8, 8), 4, axis=1).ravel()
    transported = code[order].tocsr()
    transported_norms = norms[order]
    if not np.array_equal(transported[order].indptr, code.indptr) or not np.array_equal(transported[order].indices, code.indices) or not np.array_equal(transported[order].data, code.data):
        raise ValueError('Sparse four-column transport is not an exact involution')
    if not np.array_equal(transported_norms[order], norms):
        raise ValueError('Norm four-column transport is not an exact involution')
    result = U.score_codes(transported, transported_norms, bound)
    scores = result.get('scores')
    if result['status'] == 'complete' and (scores is None or len(scores) != 2112 or
                                           not np.isfinite(np.asarray(scores)).all()):
        raise ValueError('Transported national profile invalid')
    if result['status'] == 'unsupported' and scores is not None:
        raise ValueError('Unsupported transported row has a profile')
    report = {'capture_key': key, 'raw_roll_px': 528,
              'raw_source_feature_sha256': raw['source_feature_sha256'],
              'raw_usable_bits_hex': raw['support']['usable_bits_hex'],
              'transport': 'roll each 8-cell region row by four columns, applied to saved 180-degree CSR code rows and saved norms before frozen score_codes',
              'transported_status': result['status'], 'transported_scores': scores,
              'transported_support': result['support'], 'transported_n_usable': result['n_usable'],
              'code_data_l2_squared_difference': float(abs(np.dot(code.data.astype(np.float64), code.data.astype(np.float64)) - np.dot(transported.data.astype(np.float64), transported.data.astype(np.float64)))),
              'norm_l2_squared_difference': float(abs(np.dot(norms.astype(np.float64), norms.astype(np.float64)) - np.dot(transported_norms.astype(np.float64), transported_norms.astype(np.float64)))),
              'double_transport_exact': True,
              'wall_seconds': time.monotonic() - t0, 'cpu_seconds': time.process_time() - c0,
              'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    path = DEST / 'transported_180_captures' / (ident + '.json')
    atomic_json(path, report)
    return key, bind(path)


def transport_main() -> None:
    from extract_vitl_patch_stream import area_weights_1d
    start_wall, start_cpu = time.monotonic(), time.process_time()
    check_disk()
    W = area_weights_1d(66, 8)
    patch_roll = np.roll(np.eye(66), 33, axis=1)
    region_roll = np.roll(np.eye(8), 4, axis=1)
    residual = float(np.max(np.abs(W @ patch_roll - region_roll @ W)))
    if residual > 1e-14 or not np.array_equal(region_roll @ region_roll, np.eye(8)):
        raise ValueError('Rectangular pool 180-degree transport proof failed')
    raw_path = DEST / 'national_scores_complete.json'
    raw_receipt_path = DEST / 'score_receipt.json'
    raw_receipt = json.loads(raw_receipt_path.read_text())
    raw_bound = bind(raw_path)
    if raw_bound != raw_receipt['complete_scores']:
        raise ValueError('All-recomputed raw 240-row score binding changed')
    raw_scores = json.loads(raw_path.read_text())
    keys = json.loads((PANEL / 'input_manifest.json').read_text())['capture_order']
    if len(keys) != 48 or set(keys) != set(raw_scores['captures']):
        raise ValueError('Transport source cohort mismatch')
    provenance = U.provenance()
    if provenance != raw_scores['national_provenance']:
        raise ValueError('Transport scorer provenance changed')
    bound = provenance['assets']
    tasks = [(key, raw_scores['captures'][key][4], bound) for key in keys]
    # 48 saved NPZ opens cost at most their full file size; the prior raw scoring
    # already consumed 8.859 GB of the 16 GiB cumulative feature-read allowance.
    transport_read_upper = sum((FEATURES / (sha(k.encode())[:24] + '.npz')).stat().st_size for k in keys)
    initial_read = raw_receipt['initial_scoring_execution']['saved_array_read_bytes_upper_bound']
    if initial_read + transport_read_upper > MAX_FEATURE_READ_BYTES:
        raise RuntimeError('Cumulative saved-array read allowance exceeded by transport')
    records = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('fork')) as pool:
        for key, receipt in pool.map(transport_capture, tasks):
            records[key] = receipt
            print(json.dumps({'transport_done': len(records), 'of': 48, 'key': key}), flush=True)
    if len(records) != 48:
        raise ValueError('Transported cohort incomplete')
    combined = {'schema': 'broadening_b_hq_transported_180_v1', 'status': 'complete',
                'interpretation': 'Known-coordinate 180-degree transport diagnostic of saved regional codes. Operational support and masks are freshly computed, not moved from raw rows.',
                'raw_240_scores': raw_bound, 'raw_score_receipt': bind(raw_receipt_path),
                'pooling_proof': {'source': 'panorama_family_heading_panel.py:212',
                                  'rectangular_operator': 'kron(area_weights_1d(33,8), area_weights_1d(66,8))',
                                  'horizontal_identity': 'W66x8 @ roll66(33) == roll8(4) @ W66x8',
                                  'max_abs_residual_float64': residual,
                                  'roll8_four_twice_exact_identity': True},
                'captures': {k: json.loads(Path(records[k]['path']).read_text()) for k in keys}}
    path = DEST / 'national_scores_transported_180.json'
    atomic_json(path, combined)
    output_bytes = path.stat().st_size + sum(x['bytes'] for x in records.values())
    if output_bytes + raw_receipt['output_bytes'] > MAX_OUTPUT_BYTES:
        raise RuntimeError('Combined raw and transport output allowance exceeded')
    receipt = {'schema': 'broadening_b_hq_transport_receipt_v1', 'status': 'complete',
               'captures': 48, 'transport_rows': 48, 'raw_240_scores': raw_bound,
               'output': bind(path), 'capture_receipts': records,
               'wall_seconds': time.monotonic() - start_wall,
               'parent_cpu_seconds': time.process_time() - start_cpu,
               'worker_cpu_seconds_sum': sum(combined['captures'][k]['cpu_seconds'] for k in keys),
               'worker_peak_rss_kib_max': max(combined['captures'][k]['peak_rss_kib'] for k in keys),
               'feature_read_bytes_upper_bound_this_phase': transport_read_upper,
               'feature_read_bytes_upper_bound_cumulative': initial_read + transport_read_upper,
               'output_bytes_this_phase': output_bytes,
               'pooling_proof': combined['pooling_proof'],
               'max_code_data_l2_squared_difference': max(combined['captures'][k]['code_data_l2_squared_difference'] for k in keys),
               'max_norm_l2_squared_difference': max(combined['captures'][k]['norm_l2_squared_difference'] for k in keys),
               'scorer_source': bind(Path(__file__)), 'cuda_bytes_allocated': 0}
    atomic_json(DEST / 'transport_receipt.json', receipt)
    print(json.dumps({'status': 'complete', 'transport': str(path)}), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--transport']:
        transport_main()
    else:
        main()
