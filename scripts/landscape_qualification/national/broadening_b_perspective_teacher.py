#!/usr/bin/env python3
"""Bounded four-view perspective cost check of the unchanged frozen Biel teacher."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/jubooz/landscape_signatures')
R = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_B_20261230')
PROJECTION = R / 'projection'
OUT = R / 'perspective_teacher'
TEACHER = ROOT / 'scripts/biel_visual_graph'
sys.path.insert(0, str(TEACHER))

MAX_OUTPUT_BYTES = 512 * 1024**2
MAX_RSS_KIB = 16 * 1024**2
KEYS = ('google:HBT2vDmiZV33jZkxEFOMiw', 'google:ReVHgZIr3wB-8OUxBh9QIA',
        'google:pEu4HaecdfeJwtcG8ncvhQ', 'google:7JSR_KRfSAIuCWufyn0YBA')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def bound(path: Path) -> dict:
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def atomic_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def out_size() -> int:
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())


def check_resources() -> None:
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MAX_RSS_KIB:
        raise RuntimeError('Process RSS exceeded declared 16 GiB bound')
    if out_size() > MAX_OUTPUT_BYTES:
        raise RuntimeError('Evidence output exceeded declared 512 MiB bound')


def prepare_inputs() -> tuple[np.ndarray, list[dict], list[dict]]:
    receipt_path = PROJECTION / 'receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['fov_horizontal_vertical_deg'] != [90, 90] or receipt['output_square_px'] != [128, 256]:
        raise ValueError('Projection geometry differs from qualified 90-degree square renders')
    if receipt['quartet_id'] != '00aa70e8a995f497aa5d' or len(receipt['images']) != 4:
        raise ValueError('Perspective quartet binding changed')
    arrays, rows, bindings = [], [], []
    for i, key in enumerate(KEYS):
        image_rec = receipt['images'][i]
        render = next((r for r in image_rec['renders'] if r['file'] == f'q{i}_yaw000_256.png'), None)
        if image_rec['capture_key'] != key or render is None or render['supported_pixels'] != 256**2:
            raise ValueError('Perspective input/support binding changed')
        path = PROJECTION / render['file']
        with Image.open(path) as im:
            im.load()
            if im.mode != 'RGB' or im.size != (256, 256):
                raise ValueError('Perspective render is not exact RGB 256-square')
            rgb = np.asarray(im, np.uint8)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != render['rgb_sha256']:
                raise ValueError('Perspective rendered RGB changed')
            # One fixed input recipe; the square image preserves the 90-degree HFOV.
            resized = np.asarray(im.resize((518, 518), Image.Resampling.LANCZOS), np.uint8)
        pixel_sha = hashlib.sha256(resized.tobytes()).hexdigest()
        chw = np.ascontiguousarray(resized.transpose(2, 0, 1))
        input_copy = OUT / 'inputs' / f'q{i}_yaw000_518_lanczos.png'
        input_copy.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(resized).save(input_copy, 'PNG')
        arrays.append(chw)
        rows.append({'observation_id': f'qualification:{key}:yaw000:perspective518',
                     'pixel_sha256': pixel_sha, 'generation': 'qualification_new',
                     'source': 'google', 'fov_source': 'archive_manifest',
                     'stored_hfov_deg': 90.0, 'stored_width': 518, 'stored_height': 518,
                     'metadata_json': '{}', 'image_type': 'perspective_render',
                     'reference_camera_json': None, 'reference_pixel_sha256': None})
        bindings.append({'capture_key': key, 'projection_file': bound(path),
                         'projection_rgb_sha256': render['rgb_sha256'],
                         'resized_file': bound(input_copy), 'resized_rgb_sha256': pixel_sha,
                         'resampling': 'Pillow LANCZOS RGB 256x256 to 518x518; no crop or pad',
                         'declared_hfov_deg': 90.0})
    result = np.stack(arrays)
    if result.shape != (4, 3, 518, 518) or result.dtype != np.uint8:
        raise ValueError('Teacher input tensor invalid')
    return result, rows, bindings


def compare_rows(a: dict, b: dict) -> dict:
    fields = sorted(set(a) | set(b))
    if set(a) != set(b):
        raise ValueError('Teacher result field set changed between identical batches')
    exact_arrays = ('labels', 'E', 'C', 'U', 'invalid')
    result = {'status_equal': a['status'] == b['status'], 'exact': {}, 'numeric_max_abs': {},
              'other_equal': {}}
    for k in fields:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f'Teacher array shape/dtype changed in {k}')
            if k in exact_arrays or x.dtype.kind in 'biu':
                result['exact'][k] = bool(np.array_equal(x, y))
            elif x.dtype.kind == 'f':
                finite_equal = np.array_equal(np.isfinite(x), np.isfinite(y))
                diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
                valid = np.isfinite(diff)
                result['numeric_max_abs'][k] = {'finite_pattern_equal': bool(finite_equal),
                                                'max_abs_finite': float(diff[valid].max()) if valid.any() else None,
                                                'all_values_equal_nan': bool(np.array_equal(x, y, equal_nan=True))}
            else:
                result['other_equal'][k] = bool(np.array_equal(x, y))
        else:
            result['other_equal'][k] = x == y
    return result


def main() -> None:
    # Fixed diagnostic generation: never repeat a finished model run implicitly.
    completed = OUT / 'receipt.json'
    if completed.exists():
        saved = json.loads(completed.read_text())
        if saved.get('status') == 'complete':
            print(json.dumps({'status': 'reused_completed_checkpoint', 'receipt': str(completed)}), flush=True)
            return
        raise RuntimeError('Existing non-complete receipt needs explicit diagnosis, not implicit overwrite')
    started = time.monotonic()
    cpu_started = time.process_time()
    OUT.mkdir(parents=True, exist_ok=True)
    stage = 'prepare_inputs'
    admission = None
    lock_file = None
    eng = None
    report: dict = {'schema': 'broadening_b_perspective_teacher_v1', 'status': 'running',
                    'scope': 'one qualified four-capture Google perspective quartet, same 90-degree yaw000 square renders, repeated identical batch; relation extraction cost only',
                    'fixture_resolution_limit': 'Source 1024x512 spherical raster -> 256x256 perspective render -> Pillow LANCZOS 518x518 -> frozen tower 528x528 internals; this is an engineering cost fixture, not full angular-resolution qualification.',
                    'source_search_budget': {'allowance_bytes': 2 * 1024**2,
                                             'status': 'operational_breach_uncertain',
                                             'reason': 'An exploratory rg over scripts/one_off/*.py searched unwhitelisted files; searched bytes were not measured and may exceed the allowance. No further search expansion was used. Numerical status is reported separately.'}}
    try:
        chws, rows, bindings = prepare_inputs()
        report['projection_receipt'] = bound(PROJECTION / 'receipt.json')
        report['input_bindings'] = bindings
        report['source_bindings'] = {p.name: bound(p) for p in
                                     (Path(__file__), TEACHER / 'teacher_local.py',
                                      TEACHER / 'teacher_worker.py', ROOT / 'scripts/cloud/biel/teacher_engine.py',
                                      ROOT / 'scripts/cloud/biel/teacher_core.py')}
        check_resources()
        stage = 'admit_gpu_1'
        import teacher_local as TL
        lock_file, admission = TL.admit(1)
        report['gpu_admission'] = admission
        os.environ['CUDA_VISIBLE_DEVICES'] = admission['uuid']
        stage = 'load_assets'
        import torch
        from teacher_worker import assets_root, write_result
        torch.set_num_threads(4)
        root, assets_receipt, cache = assets_root()
        report['asset_manifest'] = bound(root / 'assets.json')
        report['asset_stat_receipt'] = bound(assets_receipt)
        t0, c0 = time.monotonic(), time.process_time()
        eng = TL.load_assets(root, device='cuda:0', cpu_workers=4, cache_root=cache,
                             assets_receipt=assets_receipt, admission=admission)
        torch.cuda.synchronize()
        report['load_wall_seconds'] = time.monotonic() - t0
        report['load_cpu_seconds'] = time.process_time() - c0
        report['peak_cuda_allocated_after_load_bytes'] = int(torch.cuda.max_memory_allocated())
        report['peak_cuda_reserved_after_load_bytes'] = int(torch.cuda.max_memory_reserved())
        check_resources()
        report['stage'] = 'teacher_ready'
        atomic_json(OUT / 'progress.json', report)
        stage = 'batch_1'
        batches = []
        for repeat in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            t0, c0 = time.monotonic(), time.process_time()
            torch.cuda.synchronize()
            res = eng.batch(chws, rows, check_hooks=False)
            torch.cuda.synchronize()
            if len(res) != 4:
                raise ValueError('Frozen teacher returned wrong batch length')
            batch = {'repeat': repeat, 'wall_seconds': time.monotonic() - t0,
                     'cpu_seconds': time.process_time() - c0,
                     'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                     'peak_cuda_reserved_bytes': int(torch.cuda.max_memory_reserved()),
                     'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     'rows': []}
            for i, row_result in enumerate(res):
                if row_result['observation_id'] != rows[i]['observation_id'] or row_result['pixel_sha256'] != rows[i]['pixel_sha256']:
                    raise ValueError('Teacher output pixel/row identity differs')
                if row_result['status'] not in ('measured', 'mask_excluded'):
                    raise ValueError('Unexpected teacher status')
                out_dir = OUT / f'pass{repeat}' / f'q{i}'
                write_result(out_dir, row_result, {'row': rows[i], 'pass': repeat,
                                                   'input_binding': bindings[i], 'card': admission})
                batch['rows'].append({'capture_key': KEYS[i], 'status': row_result['status'],
                                      'teacher_arrays': bound(out_dir / 'teacher.npz'),
                                      'teacher_scalars': bound(out_dir / 'teacher.json'),
                                      'camera': row_result.get('camera'),
                                      'mask_origin': row_result.get('mask_origin')})
            batches.append((batch, res))
            report[f'pass{repeat}'] = batch
            check_resources()
            atomic_json(OUT / 'progress.json', report)
            stage = f'batch_{repeat+1}'
        comparisons = [compare_rows(batches[0][1][i], batches[1][1][i]) for i in range(4)]
        report['comparisons'] = comparisons
        report['statuses'] = [batches[0][1][i]['status'] for i in range(4)]
        report['measured_rows'] = sum(x == 'measured' for x in report['statuses'])
        report['mask_excluded_rows'] = sum(x == 'mask_excluded' for x in report['statuses'])
        report['bit_identical_masks'] = all(c['exact'].get(k) is True for c in comparisons
                                            for k in ('E', 'C', 'U', 'invalid'))
        report['bit_identical_labels'] = (all(c['exact'].get('labels') is True for c in comparisons)
                                          if report['measured_rows'] == 4 else None)
        report['relation_cost_status'] = ('measured' if report['measured_rows'] == 4 else
                                          'unmeasured: one or more rows excluded by frozen operational mask')
        report['wall_seconds'] = time.monotonic() - started
        report['cpu_seconds'] = time.process_time() - cpu_started
        report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['output_bytes_before_receipt'] = out_size()
        report['runtime_python'] = sys.executable
        report['status'] = 'complete'
        report.pop('stage', None)
        check_resources()
        atomic_json(OUT / 'receipt.json', report)
        print(json.dumps({'status': 'complete', 'measured_rows': report['measured_rows'],
                          'output': str(OUT / 'receipt.json')}), flush=True)
    except Exception as e:
        report.update(status='failed', failed_stage=stage, error=f'{type(e).__name__}: {e}',
                      traceback=traceback.format_exc()[-4000:], wall_seconds=time.monotonic() - started,
                      cpu_seconds=time.process_time() - cpu_started,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      output_bytes_before_receipt=out_size(), runtime_python=sys.executable)
        atomic_json(OUT / 'failure_receipt.json', report)
        raise
    finally:
        if eng is not None:
            eng.close()
        if lock_file is not None:
            lock_file.close()


if __name__ == '__main__':
    main()
