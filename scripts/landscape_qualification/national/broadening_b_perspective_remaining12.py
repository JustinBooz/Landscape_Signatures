#!/usr/bin/env python3
"""Frozen teacher on the twelve already-rendered nonzero-yaw perspective views."""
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

from broadening_b_perspective_teacher import ROOT, R, TEACHER, KEYS, bound, atomic_json, compare_rows

sys.path.insert(0, str(TEACHER))
PROJECTION = R / 'projection'
OUT = R / 'perspective_teacher_remaining12'
YAWS = (90, 180, 270)
MAX_OUTPUT_BYTES = 512 * 1024**2
MAX_RSS_KIB = 16 * 1024**2
MAX_CUMULATIVE_ASSET_READ_BYTES = 20 * 1024**3


def output_bytes() -> int:
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())


def check_limits() -> None:
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MAX_RSS_KIB:
        raise RuntimeError('Process exceeded 16 GiB RSS allowance')
    if output_bytes() + sum(p.stat().st_size for p in (R / 'perspective_teacher').rglob('*') if p.is_file()) > MAX_OUTPUT_BYTES:
        raise RuntimeError('Cumulative producer evidence exceeded 512 MiB allowance')


def prepare_yaw(yaw: int, projection: dict) -> tuple[np.ndarray, list[dict], list[dict]]:
    arrays, rows, bindings = [], [], []
    for i, key in enumerate(KEYS):
        image = projection['images'][i]
        name = f'q{i}_yaw{yaw:03}_256.png'
        render = next((x for x in image['renders'] if x['file'] == name), None)
        if image['capture_key'] != key or render is None or render['size'] != 256 or render['supported_pixels'] != 256**2:
            raise ValueError(f'Projection input/support binding invalid: {name}')
        path = PROJECTION / name
        with Image.open(path) as im:
            im.load()
            if im.mode != 'RGB' or im.size != (256, 256):
                raise ValueError(f'Unexpected RGB geometry: {name}')
            original_rgb = np.asarray(im, np.uint8)
            if hashlib.sha256(original_rgb.tobytes()).hexdigest() != render['rgb_sha256']:
                raise ValueError(f'Projection pixel hash changed: {name}')
            resized = np.asarray(im.resize((518, 518), Image.Resampling.LANCZOS), np.uint8)
        pixel_sha = hashlib.sha256(resized.tobytes()).hexdigest()
        chw = np.ascontiguousarray(resized.transpose(2, 0, 1))
        input_copy = OUT / 'inputs' / f'q{i}_yaw{yaw:03}_518_lanczos.png'
        input_copy.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(resized).save(input_copy, 'PNG')
        arrays.append(chw)
        rows.append({'observation_id': f'qualification:{key}:yaw{yaw:03}:perspective518',
                     'pixel_sha256': pixel_sha, 'generation': 'qualification_new',
                     'source': 'google', 'fov_source': 'archive_manifest',
                     'stored_hfov_deg': 90.0, 'stored_width': 518, 'stored_height': 518,
                     'metadata_json': '{}', 'image_type': 'perspective_render',
                     'reference_camera_json': None, 'reference_pixel_sha256': None})
        bindings.append({'capture_key': key, 'yaw_deg': yaw, 'projection_file': bound(path),
                         'projection_rgb_sha256': render['rgb_sha256'],
                         'resized_file': bound(input_copy), 'resized_rgb_sha256': pixel_sha,
                         'resampling': 'Pillow LANCZOS RGB 256x256 to 518x518; no crop or pad',
                         'declared_hfov_deg': 90.0})
    chws = np.stack(arrays)
    if chws.dtype != np.uint8 or chws.shape != (4, 3, 518, 518):
        raise ValueError('Teacher batch input tensor invalid')
    return chws, rows, bindings


def main() -> None:
    # Fixed diagnostic generation: never repeat a finished model run implicitly.
    completed = OUT / 'receipt.json'
    if completed.exists():
        saved = json.loads(completed.read_text())
        if saved.get('status') == 'complete':
            print(json.dumps({'status': 'reused_completed_checkpoint', 'receipt': str(completed)}), flush=True)
            return
        raise RuntimeError('Existing non-complete receipt needs explicit diagnosis, not implicit overwrite')
    start_wall, start_cpu = time.monotonic(), time.process_time()
    OUT.mkdir(parents=True, exist_ok=True)
    lock_file = None
    eng = None
    stage = 'preflight'
    report = {'schema': 'broadening_b_perspective_remaining12_v1', 'status': 'running',
              'scope': 'Engineering coverage extension after the fixed yaw0 quartet had 0/4 eligible views. Exactly q0–q3 at yaw90/180/270; no new images, angles, resampling or eligibility rules. Not a confirmation population.',
              'yaw0_receipt': bound(R / 'perspective_teacher' / 'receipt.json'),
              'original_yaw0_outcome': '0/4 measured; all U>8 and mask_excluded',
              'source_search_budget': {'allowance_bytes': 2 * 1024**2,
                                       'status': 'operational_breach_uncertain_in_initial_lookup',
                                       'reason': 'Earlier broad scripts/one_off/*.py rg searched unwhitelisted files; byte cost uncertain and may exceed allowance. No further expansion.'},
              'fixture_resolution_limit': 'Source 1024x512 spherical raster -> 256x256 perspective render -> Pillow LANCZOS 518x518 -> frozen tower 528x528 internals; cost fixture only.'}
    try:
        projection_path = PROJECTION / 'receipt.json'
        projection = json.loads(projection_path.read_text())
        if (projection['fov_horizontal_vertical_deg'] != [90, 90] or
            projection['output_square_px'] != [128, 256] or
            projection['quartet_id'] != '00aa70e8a995f497aa5d' or
            len(projection['images']) != 4):
            raise ValueError('Qualified projection manifest differs')
        report['projection_receipt'] = bound(projection_path)
        report['source_bindings'] = {p.name: bound(p) for p in
                                     (Path(__file__), ROOT / 'scripts/landscape_qualification/national/broadening_b_perspective_teacher.py',
                                      TEACHER / 'teacher_local.py', TEACHER / 'teacher_worker.py',
                                      ROOT / 'scripts/cloud/biel/teacher_engine.py', ROOT / 'scripts/cloud/biel/teacher_core.py')}
        inputs = {yaw: prepare_yaw(yaw, projection) for yaw in YAWS}
        report['inputs'] = {str(yaw): inputs[yaw][2] for yaw in YAWS}
        check_limits()
        import teacher_local as TL
        stage = 'admit_gpu_1'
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
        # Conservative upper bound: even if every manifest file were read in
        # both producer loads, the two copies remain under the 20 GiB allowance.
        assets = json.loads((root / 'assets.json').read_text())
        one_load_all_file_upper = sum(int(v['bytes']) for v in assets['files'].values())
        cumulative_upper = 2 * one_load_all_file_upper
        if cumulative_upper > MAX_CUMULATIVE_ASSET_READ_BYTES:
            raise RuntimeError('Cumulative conservative asset-read upper bound exceeds 20 GiB')
        report['asset_read_budget'] = {'allowance_bytes': MAX_CUMULATIVE_ASSET_READ_BYTES,
                                        'one_load_all_manifest_files_upper_bound_bytes': one_load_all_file_upper,
                                        'two_loads_cumulative_upper_bound_bytes': cumulative_upper,
                                        'meaning': 'Conservative declared-file upper bound; actual loader may page fewer bytes and cache reuse is not claimed as zero I/O.'}
        t0, c0 = time.monotonic(), time.process_time()
        eng = TL.load_assets(root, device='cuda:0', cpu_workers=4, cache_root=cache,
                             assets_receipt=assets_receipt, admission=admission)
        torch.cuda.synchronize()
        report['load_wall_seconds'] = time.monotonic() - t0
        report['load_cpu_seconds'] = time.process_time() - c0
        report['peak_cuda_allocated_after_load_bytes'] = int(torch.cuda.max_memory_allocated())
        check_limits()
        atomic_json(OUT / 'progress.json', report)
        first_eligible = None
        first_results = {}
        for yaw in YAWS:
            stage = f'batch_yaw{yaw:03}'
            chws, rows, bindings = inputs[yaw]
            torch.cuda.reset_peak_memory_stats()
            t0, c0 = time.monotonic(), time.process_time()
            torch.cuda.synchronize()
            results = eng.batch(chws, rows, check_hooks=False)
            torch.cuda.synchronize()
            if len(results) != 4:
                raise ValueError('Frozen teacher returned wrong row count')
            batch = {'yaw_deg': yaw, 'wall_seconds': time.monotonic() - t0,
                     'cpu_seconds': time.process_time() - c0,
                     'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                     'peak_cuda_reserved_bytes': int(torch.cuda.max_memory_reserved()),
                     'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     'rows': []}
            for i, result in enumerate(results):
                if (result['observation_id'] != rows[i]['observation_id'] or
                    result['pixel_sha256'] != rows[i]['pixel_sha256'] or
                    result['status'] not in ('measured', 'mask_excluded')):
                    raise ValueError('Frozen teacher row identity/status mismatch')
                result_dir = OUT / f'yaw{yaw:03}' / f'q{i}'
                write_result(result_dir, result, {'row': rows[i], 'input_binding': bindings[i],
                                                  'card': admission, 'batch_yaw_deg': yaw})
                batch['rows'].append({'capture_key': KEYS[i], 'status': result['status'],
                                      'arrays': bound(result_dir / 'teacher.npz'),
                                      'scalars': bound(result_dir / 'teacher.json'),
                                      'camera': result.get('camera'),
                                      'mask_origin': result.get('mask_origin')})
            report[f'yaw{yaw:03}'] = batch
            first_results[yaw] = results
            if first_eligible is None and any(r['status'] == 'measured' for r in results):
                first_eligible = yaw
            check_limits()
            atomic_json(OUT / 'progress.json', report)
        report['first_eligible_yaw'] = first_eligible
        if first_eligible is not None:
            yaw = first_eligible
            stage = f'repeat_yaw{yaw:03}'
            chws, rows, bindings = inputs[yaw]
            torch.cuda.reset_peak_memory_stats()
            t0, c0 = time.monotonic(), time.process_time()
            torch.cuda.synchronize()
            repeat = eng.batch(chws, rows, check_hooks=False)
            torch.cuda.synchronize()
            if len(repeat) != 4:
                raise ValueError('Repeat teacher batch length differs')
            repeat_report = {'yaw_deg': yaw, 'wall_seconds': time.monotonic() - t0,
                             'cpu_seconds': time.process_time() - c0,
                             'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                             'peak_cuda_reserved_bytes': int(torch.cuda.max_memory_reserved()),
                             'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                             'rows': [], 'comparisons': []}
            for i, result in enumerate(repeat):
                result_dir = OUT / f'repeat_yaw{yaw:03}' / f'q{i}'
                write_result(result_dir, result, {'row': rows[i], 'input_binding': bindings[i],
                                                  'card': admission, 'batch_yaw_deg': yaw, 'repeat': True})
                repeat_report['rows'].append({'capture_key': KEYS[i], 'status': result['status'],
                                              'arrays': bound(result_dir / 'teacher.npz'),
                                              'scalars': bound(result_dir / 'teacher.json')})
                repeat_report['comparisons'].append(compare_rows(first_results[yaw][i], result))
            report['repeat_first_eligible_batch'] = repeat_report
            check_limits()
        else:
            report['repeat_first_eligible_batch'] = None
        statuses = [report[f'yaw{yaw:03}']['rows'][i]['status'] for yaw in YAWS for i in range(4)]
        report['statuses'] = statuses
        report['measured_rows'] = statuses.count('measured')
        report['mask_excluded_rows'] = statuses.count('mask_excluded')
        report['full_fixed_16_grid'] = {'yaw0': ['mask_excluded'] * 4,
                                        'yaw90': statuses[0:4], 'yaw180': statuses[4:8],
                                        'yaw270': statuses[8:12]}
        report['relation_cost_status'] = ('measured for eligible rows only' if report['measured_rows'] else
                                          'unmeasured: all 16 fixed views mask_excluded')
        report['wall_seconds'] = time.monotonic() - start_wall
        report['cpu_seconds'] = time.process_time() - start_cpu
        report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['output_bytes_before_receipt'] = output_bytes()
        report['runtime_python'] = sys.executable
        report['status'] = 'complete'
        check_limits()
        atomic_json(OUT / 'receipt.json', report)
        print(json.dumps({'status': 'complete', 'measured_rows': report['measured_rows'],
                          'output': str(OUT / 'receipt.json')}), flush=True)
    except Exception as e:
        report.update(status='failed', failed_stage=stage, error=f'{type(e).__name__}: {e}',
                      traceback=traceback.format_exc()[-4000:],
                      wall_seconds=time.monotonic() - start_wall,
                      cpu_seconds=time.process_time() - start_cpu,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      output_bytes_before_receipt=output_bytes(), runtime_python=sys.executable)
        atomic_json(OUT / 'failure_receipt.json', report)
        raise
    finally:
        if eng is not None:
            eng.close()
        if lock_file is not None:
            lock_file.close()


if __name__ == '__main__':
    main()
