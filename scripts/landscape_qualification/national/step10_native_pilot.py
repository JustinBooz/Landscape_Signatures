#!/usr/bin/env python3
"""One finite Step 10 native DINOv3-7B extraction/storage pilot.

Consumes 48 already eligible, prepared Google captures. Retains exact bf16
native patch bits and float32 8x8 regional fields, then forms the frozen
Step 9 sector packets. No model fitting, population selection, or effect test.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
from PIL import Image

import step9_native7b_extract as extraction
import step9_native7b_analysis as arrangement

INTERFACE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_native7b_replication_20261230/extraction/interface.json')
MAX_JSON = 2 * 1024**2
MIN_DISK_FREE = 80 * 1024**3
MIN_MEM_AVAILABLE = 24 * 1024**3
MAX_RSS = 48 * 1024**3
MAX_VRAM = 18 * 1024**3


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def small_json(path: Path) -> tuple[dict, bytes]:
    if path.stat().st_size > MAX_JSON:
        raise ValueError(f'Named JSON source exceeds bound: {path}')
    raw = path.read_bytes()
    return json.loads(raw), raw


def write_new_json(path: Path, value: dict) -> None:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if path.exists():
        if path.read_bytes() == raw:
            return
        raise FileExistsError(f'Refuse to replace receipt: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('xb') as stream:
        stream.write(raw)
    os.replace(tmp, path)


def process_io() -> dict[str, int]:
    return {k: int(v) for k, v in (line.split(': ', 1) for line in
            Path('/proc/self/io').read_text().splitlines()) if k in
            ('rchar', 'wchar', 'read_bytes', 'write_bytes')}


def delta_io(a: dict, b: dict) -> dict:
    return {k: b[k] - a[k] for k in a}


def headroom(output: Path) -> dict:
    available = next(int(s.split()[1]) * 1024 for s in
                     Path('/proc/meminfo').read_text().splitlines()
                     if s.startswith('MemAvailable:'))
    free = shutil.disk_usage(output).free
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if available < MIN_MEM_AVAILABLE or free < MIN_DISK_FREE or peak > MAX_RSS:
        raise RuntimeError(f'Physical resource headroom: RAM={available}, disk={free}, RSS={peak}')
    return {'mem_available_bytes': available, 'disk_free_bytes': free,
            'peak_rss_bytes': peak}


def frozen_model() -> tuple[dict, str]:
    interface, raw = small_json(INTERFACE)
    if interface.get('schema') != 'step9_native7b_extraction_interface/1':
        raise ValueError('Frozen native interface schema differs')
    model = interface['model']
    weight = Path(model['weight_path'])
    st = weight.stat()
    stat = {'device': st.st_dev, 'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns}
    if st.st_size != model['weight_size_bytes'] or stat != model['weight_stat']:
        raise ValueError('Frozen checkpoint stat changed; do not infer the old SHA applies')
    for name, expected in model['source_sha256'].items():
        p = Path(name)
        if p.stat().st_size > MAX_JSON or extraction.sha_file(p) != expected:
            raise ValueError(f'Frozen native source changed: {name}')
    if digest(extraction.pool_operator().tobytes()) != interface['regional']['operator_sha256']:
        raise ValueError('Frozen regional pool operator differs')
    return interface, digest(raw)


def prepared_faces(manifest: Path, measurement_root: Path) -> tuple[list[dict], str, int, str]:
    source, raw = small_json(manifest)
    rows = source.get('captures')
    if source.get('schema') != 'step9_repeat_measure_manifest/1' or not isinstance(rows, list) or len(rows) != 48:
        raise ValueError('Pilot requires exactly 48 selected captures')
    plan, plan_raw = small_json(measurement_root / 'plan.json')
    plan_sha = digest(plan_raw)
    if (plan.get('schema') != 'step10_pilot_plan/1' or
            plan.get('manifest_sha256') != digest(raw) or
            plan.get('capture_count') != 48 or
            plan.get('capture_keys') != [r['key'] for r in rows] or
            plan.get('face_count') != 384 or
            plan.get('phase_degrees') != [0, 45] or
            plan.get('width') != 1024):
        raise ValueError('Prepared measurement plan schema differs')
    keys = set()
    units = []
    input_bytes = 0
    for row in rows:
        key = row['key']
        if (not isinstance(key, str) or not key.startswith('google:') or key in keys or
                row.get('eligibility', {}).get('status') != 'accepted' or
                row.get('needed_widths') != [1024]):
            raise ValueError(f'Pilot capture identity/eligibility differs: {key}')
        keys.add(key)
        key_sha = digest(key.encode())
        rings = []
        for phase in (0, 45):
            d = measurement_root / 'units' / key_sha / 'w1024' / f'p{phase:03d}'
            inp, input_raw = small_json(d / 'input.json')
            input_bytes += len(input_raw)
            faces = inp.get('faces')
            if (inp.get('capture_key') != key or inp.get('phase_deg') != phase or
                    inp.get('width_height') != [1024, 512] or
                    inp.get('source_path') != row['source_file']['path'] or
                    inp.get('source_sha256') != row['source_file']['sha256'] or
                    inp.get('plan_sha256') != plan_sha or
                    not isinstance(faces, list) or len(faces) != 4):
                raise ValueError(f'Prepared ring identity differs: {d}')
            slots = {f['slot']: f for f in faces}
            if set(slots) != set(range(4)):
                raise ValueError(f'Prepared slots differ: {d}')
            for slot in range(4):
                f = slots[slot]
                if (Path(f['path']).resolve() != (d / f'f{slot}.png').resolve() or
                        f.get('source_width') != 1024 or
                        f.get('yaw_deg') != 90.0*slot + phase):
                    raise ValueError(f'Prepared face identity differs: {d}')
            rings.append([dict(slots[s], input_sha256=digest(input_raw)) for s in range(4)])
        units.append({'key': key, 'key_sha256': key_sha, 'rings': rings})
    return units, digest(raw), input_bytes, plan_sha


def exact_arrays(values, expected: dict[str, np.ndarray]) -> bool:
    return set(values.files) == set(expected) and all(
        values[k].shape == v.shape and values[k].dtype == v.dtype and
        values[k].tobytes() == v.tobytes() for k, v in expected.items())


def fsync_file(path: Path) -> float:
    started = time.monotonic()
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    return time.monotonic() - started


def save_exact(path: Path, patch_bits: np.ndarray, regional: np.ndarray) -> tuple[int, float, float, float]:
    if path.exists():
        raise FileExistsError(f'Face output already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    tmp = path.with_name(path.stem + '.tmp.npz')
    if tmp.exists():
        raise FileExistsError(f'Partial face output exists: {tmp}')
    np.savez_compressed(tmp, patch_bf16_bits=patch_bits, regional_float32=regional)
    compression = time.monotonic() - t
    sync_seconds = fsync_file(tmp)
    os.replace(tmp, path)
    t = time.monotonic()
    with np.load(path, allow_pickle=False) as values:
        exact = exact_arrays(values, {'patch_bf16_bits': patch_bits, 'regional_float32': regional})
    readback = time.monotonic() - t
    if not exact:
        raise RuntimeError(f'Lossless compressed readback differs: {path}')
    return path.stat().st_size, compression, sync_seconds, readback


def sector_probe() -> float:
    """Tiny CPU oracle for the imported frozen centered K2 operator."""
    rng = np.random.default_rng(20261230)
    a = {f'dense_m{m}': rng.normal(size=(8, 6)) + 1j*rng.normal(size=(8, 6))
         for m in (1, 2)}
    a['m0_content'] = rng.normal(size=2)
    got = arrangement.kernel_terms(a, a)
    error = max(abs(got[variant]['centered'] - sum(
        arrangement.explicit_kernel(a, a, variant, m, 'centered') for m in (1, 2)))
        for variant in arrangement.VARIANTS)
    if error > 1e-8:
        raise AssertionError(f'Frozen sector K2 CPU oracle differs: {error}')
    return float(error)


def run(manifest: Path, measurement_root: Path, output: Path) -> None:
    started = time.monotonic()
    io_start = process_io()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Pilot output is already populated; no duplicate inference: {output}')
    output.mkdir(parents=True, exist_ok=True)
    interface, interface_sha = frozen_model()
    units, manifest_sha, input_json_bytes, plan_sha = prepared_faces(manifest, measurement_root)
    oracle_error = sector_probe()
    first_headroom = headroom(output)
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None, '', interface['model']['gpu_uuid']):
        raise RuntimeError('Foreign visible CUDA device')
    sys.path.insert(0, str(extraction.LOADER_DIR))
    import gpu_admission
    admission_fh, admission = gpu_admission.admit('Step 10 finite native7B 48-capture storage pilot', card='5090')
    try:
        return run_admitted(manifest, measurement_root, output, started, io_start, interface,
                            interface_sha, units, manifest_sha, input_json_bytes, plan_sha,
                            oracle_error, first_headroom, admission, gpu_admission)
    finally:
        admission_fh.close()


def run_admitted(manifest, measurement_root, output, started, io_start, interface,
                 interface_sha, units, manifest_sha, input_json_bytes, plan_sha,
                 oracle_error, first_headroom, admission, gpu_admission) -> None:
    import torch
    from torchvision.transforms import v2 as T
    import native7b_query
    gpu_admission.verify_torch_device('5090')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    load_started = time.monotonic()
    model, load_info = native7b_query.load(threads=4, device='cuda')
    load_seconds = time.monotonic() - load_started
    pool = torch.from_numpy(extraction.pool_operator()).to('cuda')
    preprocess = T.Compose([
        T.ToImage(), T.ToDtype(torch.float32, scale=True),
        T.Resize((528, 528), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    model_vram = {'allocated_bytes': torch.cuda.memory_allocated(),
                  'reserved_bytes': torch.cuda.memory_reserved(),
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    totals = dict(source_png_bytes=0, compressed_bytes=0, logical_uncompressed_bytes=0,
                  logical_readback_bytes=0, capture_receipt_bytes=0,
                  inference_pool_transfer_seconds=0., compression_seconds=0.,
                  fsync_seconds=0., readback_seconds=0., consumer_seconds=0., faces=0, captures=0)
    capture_receipts = []
    for ci, unit in enumerate(units):
        capture_started = time.monotonic()
        if ci % 4 == 0:
            headroom(output)
        rings = []
        face_receipts = []
        for ri, faces in enumerate(unit['rings']):
            regional_ring = []
            for slot, f in enumerate(faces):
                path = Path(f['path'])
                raw = path.read_bytes()
                totals['source_png_bytes'] += len(raw)
                image = Image.open(io.BytesIO(raw)).convert('RGB')
                if image.size != (518, 518) or digest(image.tobytes()) != f['rgb_sha256']:
                    raise ValueError(f'Prepared face RGB binding changed: {path}')
                x = preprocess(image)
                if tuple(x.shape) != (3, 528, 528) or x.dtype != torch.float32:
                    raise RuntimeError('Native preprocessing contract changed')
                t = time.monotonic()
                with torch.inference_mode():
                    ff = model.forward_features(x.unsqueeze(0).to(device='cuda', dtype=torch.bfloat16))
                    patch = ff['x_norm_patchtokens']
                    if (tuple(patch.shape) != (1, 1089, 4096) or
                            tuple(ff['x_prenorm'].shape) != (1, 1094, 4096) or
                            model.n_storage_tokens != 4 or patch.dtype != torch.bfloat16 or
                            not bool(torch.isfinite(patch).all())):
                        raise RuntimeError('Native token contract changed')
                    regional = (pool @ patch.float()).squeeze(0).cpu().numpy()
                    bits = patch.cpu().contiguous().view(torch.int16).numpy().view(np.uint16).copy()
                    torch.cuda.synchronize()
                inference_seconds = time.monotonic() - t
                totals['inference_pool_transfer_seconds'] += inference_seconds
                if (regional.shape != (64, 4096) or regional.dtype != np.float32 or
                        not np.isfinite(regional).all() or bits.shape != (1, 1089, 4096)):
                    raise RuntimeError('Native stored arrays differ')
                out = output / 'faces' / unit['key_sha256'] / f'p{ri*45:03d}' / f'f{slot}.npz'
                size, compression, sync_seconds, readback = save_exact(out, bits, regional)
                totals['compression_seconds'] += compression
                totals['fsync_seconds'] += sync_seconds
                totals['readback_seconds'] += readback
                totals['compressed_bytes'] += size
                totals['logical_uncompressed_bytes'] += bits.nbytes + regional.nbytes
                totals['logical_readback_bytes'] += bits.nbytes + regional.nbytes
                totals['faces'] += 1
                regional_ring.append(regional)
                face_receipts.append({'phase_deg': ri*45, 'slot': slot,
                                      'sequence_index': 8*ci + 4*ri + slot,
                                      'source_path': str(path), 'source_bytes': len(raw),
                                      'source_sha256': digest(raw), 'rgb_sha256': f['rgb_sha256'],
                                      'prepared_input_sha256': f['input_sha256'],
                                      'output_path': str(out), 'output_bytes': size,
                                      'output_sha256': extraction.sha_file(out),
                                      'inference_pool_transfer_seconds': inference_seconds,
                                      'compression_seconds': compression,
                                      'fsync_seconds': sync_seconds,
                                      'readback_seconds': readback})
                if max(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()) > MAX_VRAM:
                    raise RuntimeError('Physical 5090 VRAM safeguard exceeded')
            rings.append(np.stack(regional_ring))
        t = time.monotonic()
        block = arrangement.block_from_fields(rings)
        self_k2 = arrangement.kernel_terms(block, block)
        if any(not np.isfinite(v) for row in self_k2.values() for v in row.values()):
            raise RuntimeError('Frozen self K2 consumer yielded nonfinite values')
        block_path = output / 'moments' / f"{unit['key_sha256']}.npz"
        block_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(block_path, **block)
        moments_fsync = fsync_file(block_path)
        totals['fsync_seconds'] += moments_fsync
        with np.load(block_path, allow_pickle=False) as values:
            if not exact_arrays(values, block):
                raise RuntimeError('Frozen moment lossless readback differs')
        totals['consumer_seconds'] += time.monotonic() - t
        totals['compressed_bytes'] += block_path.stat().st_size
        totals['logical_uncompressed_bytes'] += sum(v.nbytes for v in block.values())
        totals['logical_readback_bytes'] += sum(v.nbytes for v in block.values())
        totals['captures'] += 1
        receipt = {'schema': 'step10_native_capture/1', 'capture_key': unit['key'],
                   'key_sha256': unit['key_sha256'], 'faces': face_receipts,
                   'moments_path': str(block_path), 'moments_sha256': extraction.sha_file(block_path),
                   'moments_bytes': block_path.stat().st_size,
                   'moments_fsync_seconds': moments_fsync,
                   'capture_elapsed_seconds': time.monotonic()-capture_started,
                   'self_k2_consumer': self_k2}
        receipt_path = output / 'receipts' / f"{unit['key_sha256']}.json"
        write_new_json(receipt_path, receipt)
        totals['capture_receipt_bytes'] += receipt_path.stat().st_size
        capture_receipts.append({'path': str(receipt_path), 'sha256': extraction.sha_file(receipt_path)})
        print(f'[step10-native] captures {ci+1}/48 faces {totals["faces"]}/384', flush=True)
    end_io = process_io()
    write_new_json(output / 'run_receipt.json', {
        'schema': 'step10_native_pilot_run/1', 'status': 'complete',
        'manifest_path': str(manifest), 'manifest_sha256': manifest_sha,
        'measurement_plan_sha256': plan_sha,
        'measurement_root': str(measurement_root), 'prepared_input_json_bytes': input_json_bytes,
        'native_interface_path': str(INTERFACE), 'native_interface_sha256': interface_sha,
        'weight_sha256_reused_from_frozen_interface': interface['model']['weight_sha256'],
        'weight_stat_reverified': interface['model']['weight_stat'],
        'native_extractor_sha256': extraction.sha_file(Path(extraction.__file__)),
        'sector_operator_sha256': extraction.sha_file(Path(arrangement.__file__)),
        'pilot_script_sha256': extraction.sha_file(Path(__file__)),
        'sector_cpu_oracle_max_absolute_error': oracle_error,
        'run_config': {'capture_count': 48, 'face_count': 384, 'source_width': 1024,
                       'phases_deg': [0, 45], 'slots': [0, 1, 2, 3], 'face_side': 518,
                       'native_input_side': 528, 'model_batch_size': 1,
                       'patch_storage': 'lossless compressed uint16 bf16 bits',
                       'regional_storage': 'lossless compressed float32',
                       'max_rss_bytes': MAX_RSS, 'max_vram_allocated_or_reserved_bytes': MAX_VRAM,
                       'min_disk_free_bytes': MIN_DISK_FREE,
                       'min_mem_available_bytes': MIN_MEM_AVAILABLE},
        'model_load': load_info, 'admission': admission,
        'timings_seconds': {'total': time.monotonic()-started, 'startup_and_preflight_to_load':
                           load_started-started, 'load': load_seconds, **{k: v for k, v in totals.items()
                           if k.endswith('_seconds')}},
        'totals': {k: v for k, v in totals.items() if not k.endswith('_seconds')},
        'process_io_delta': delta_io(io_start, end_io),
        'first_headroom': first_headroom, 'final_headroom': headroom(output),
        'vram_after_model_load': model_vram,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'peak_vram_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_vram_reserved_bytes': torch.cuda.max_memory_reserved(),
        'capture_receipts': capture_receipts,
        'scope': 'native7B pilot extraction and frozen sector packet consumer only; no fits or effect test'})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--measurement-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest.resolve(), args.measurement_root.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
