#!/usr/bin/env python3
"""Versioned whole-equirectangular panorama extraction; no crop or heading fit.

``prepare`` verifies the frozen source PNGs and writes a CPU-only inspection.
``extract`` runs one frozen backbone, one model per process, from that manifest.
The eight 45-degree seam origins are fixed before any model outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import resource
import socket
import time
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw

ROOT = Path('/home/jubooz/landscape_signatures')
PARENT = ROOT / 'scripts/landscape_qualification/national/panorama_frozen_encoder_extract.py'
CANVAS_WH = (448, 224)
ROLLS = tuple(range(0, 448, 56))
DIMS = {'dino': 4096, 'aim': 4096, 'vjepa2': 1664}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def sha_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def binding(path):
    path = Path(path)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha_file(path)}


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def exact_rgb(source, expected):
    path = Path(source['path'])
    blob = path.read_bytes()
    if len(blob) != source['bytes'] or sha_bytes(blob) != source['sha256']:
        raise RuntimeError(f'original PNG binding changed: {path}')
    import io
    with Image.open(io.BytesIO(blob)) as img:
        img.load()
        if img.mode != 'RGB' or img.width != 2 * img.height or (img.width, img.height) != tuple(expected):
            raise RuntimeError(f'not an exact 2:1 RGB original: {path} {img.mode} {img.size}')
        rgb = np.asarray(img.resize(CANVAS_WH, Image.Resampling.BICUBIC), dtype=np.uint8).copy()
    if rgb.shape != (224, 448, 3):
        raise RuntimeError('invalid prepared raster shape')
    return rgb


def roll_rgb(rgb, shift):
    # Positive axis-1 shift is a fixed cyclic seam relocation, not alignment.
    return np.ascontiguousarray(np.roll(rgb, shift, axis=1))


def contact(rows, title, out):
    w, h = CANVAS_WH
    sheet = Image.new('RGB', (w * 2, (h + 30) * ((len(rows) + 1) // 2) + 24), (245, 245, 245))
    d = ImageDraw.Draw(sheet)
    d.text((8, 5), title, fill=(0, 0, 0))
    for i, (label, rgb) in enumerate(rows):
        x = (i % 2) * w
        y = 24 + (i // 2) * (h + 30)
        sheet.paste(Image.fromarray(rgb), (x, y))
        d.text((x + 5, y + h + 4), label[:65], fill=(0, 0, 0))
    sheet.save(out, format='PNG')


def prepare(args):
    source = json.loads(args.source_manifest.read_text())
    frames = source.get('frames')
    quartets = source.get('quartets')
    if len(frames) != 320 or not isinstance(quartets, list) or not quartets:
        raise RuntimeError('expected frozen 320-frame, nonempty-quartet source manifest')
    by_key = {r['capture_key']: r for r in frames}
    if len(by_key) != len(frames):
        raise RuntimeError('duplicate capture key')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    input_rows = []
    first = quartets[0]
    first_keys = first['keys']
    if len(first_keys) != 4 or any(k not in by_key for k in first_keys):
        raise RuntimeError('first quartet does not resolve to four captures')
    first_rgb = {}
    source_sizes = {}
    image_diagnostics = {}
    for f in frames:
        rgb = exact_rgb(f['file'], (f['width'], f['height']))
        source_sizes[f['capture_key']] = [f['width'], f['height']]
        black = np.max(rgb, axis=2) < 8
        seam = np.abs(rgb[:, 0, :].astype(np.float32) - rgb[:, -1, :].astype(np.float32)).mean()
        interior = np.abs(rgb[:, 1:, :].astype(np.float32) - rgb[:, :-1, :].astype(np.float32)).mean()
        image_diagnostics[f['capture_key']] = {
            'black_pixel_fraction_lt8': float(black.mean()),
            'black_row_fraction_majority': float((black.mean(axis=1) >= 0.5).mean()),
            'black_column_fraction_majority': float((black.mean(axis=0) >= 0.5).mean()),
            'black_fraction_eight_horizontal_bands': [float(z.mean()) for z in np.array_split(black, 8, axis=1)],
            'seam_mean_abs_rgb_difference': float(seam),
            'interior_adjacent_column_mean_abs_rgb_difference': float(interior),
            'seam_to_interior_difference_ratio': float(seam / interior) if interior > 0 else None,
        }
        if f['capture_key'] in first_keys:
            first_rgb[f['capture_key']] = rgb
        for shift in ROLLS:
            input_rows.append({'uid': f["capture_key"] + f'|whole448x224|roll{shift:03d}',
                               'capture_key': f['capture_key'], 'roll_px': shift,
                               'source_file': f['file'], 'source_wh': [f['width'], f['height']]})
    if len(input_rows) != 2560 or len({x['uid'] for x in input_rows}) != 2560:
        raise RuntimeError('unexpected prepared input count or duplicates')
    # Store lossless, byte-exact model-input RGB rasters for the first quartet
    # and all fixed seam variants of its first member.
    canary = [(k, 0, first_rgb[k]) for k in first_keys]
    for shift in ROLLS[1:]:
        canary.append((first_keys[0], shift, roll_rgb(first_rgb[first_keys[0]], shift)))
    raster = np.stack([r for _, _, r in canary], axis=0)
    raster_path = out / 'canary_rgb_uint8.npy'
    np.save(raster_path, raster, allow_pickle=False)
    contact([(k + f' roll={shift}', r) for k, shift, r in canary[:4]],
            'First frozen quartet; exact full-frame model RGB inputs; roll 0', out / 'quartet_roll0.png')
    contact([(f'roll={shift} px / {shift // 56 * 45} degrees', roll_rgb(first_rgb[first_keys[0]], shift))
             for shift in ROLLS], 'Same panorama; eight fixed seam origins', out / 'seam_variants.png')
    m = {'schema': 'whole_panorama_input_manifest_v1', 'source_manifest': binding(args.source_manifest),
         'source_selection': {'first_quartet_id': first['quartet_id'], 'first_quartet_keys': first_keys},
         'geometry': {'source_projection': 'equirectangular', 'canvas_wh': list(CANVAS_WH),
                      'resize': 'Pillow RGB bicubic of entire 2:1 frame', 'crop': None, 'padding': None,
                      'pillow_version': PIL.__version__,
                      'roll_px': list(ROLLS), 'roll_operation': 'numpy.roll(axis=1, positive shift)',
                      'heading_optimization': False},
         'counts': {'captures': len(frames), 'inputs': len(input_rows)},
         'canary_rgb': {'binding': binding(raster_path),
                        'rows': [{'capture_key': k, 'roll_px': shift,
                                  'rgb_sha256': sha_bytes(r.tobytes())} for k, shift, r in canary]},
         'contact_sheets': [binding(out / 'quartet_roll0.png'), binding(out / 'seam_variants.png')],
         'items': input_rows}
    atomic_json(out / 'input_manifest.json', m)
    atomic_json(out / 'receipt.json', {'status': 'complete', 'input_manifest': binding(out / 'input_manifest.json'),
                                      'script': binding(Path(__file__)), 'source_sizes': source_sizes,
                                      'image_diagnostics': image_diagnostics,
                                      'diagnostics_are_exclusions': False,
                                      'cpu_only': True})
    print(json.dumps({'status': 'prepared_cpu_only', 'captures': len(frames),
                      'inputs': len(input_rows), 'manifest': str(out / 'input_manifest.json')}))


def parent_module():
    spec = importlib.util.spec_from_file_location('frozen_encoder_adapter', PARENT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def preprocess(model_name, rgb, mod, device):
    import torch
    u = torch.from_numpy(rgb.copy()).permute(2, 0, 1).contiguous()
    if model_name == 'dino':
        # Identical ToDtype(scale=True) + ImageNet normalization to native DINO,
        # except the already-full-frame 448x224 tensor must never be cropped.
        x = u.to(torch.float32).div(255.0)
        mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
        return x.sub(mean).div(std).to(device=device, dtype=torch.bfloat16)
    if model_name == 'aim':
        return mod.gpu_normalize(u.unsqueeze(0), device, torch.bfloat16)[0]
    return mod.gpu_normalize(u.unsqueeze(0), device)[0]


def extract(args):
    if args.batch < 1 or args.batch > 4:
        raise SystemExit('--batch must be 1..4')
    if not args.device.startswith('cuda'):
        raise SystemExit('GPU extraction requires an explicit CUDA device')
    import torch
    manifest_blob = args.input_manifest.read_bytes()
    m = json.loads(manifest_blob)
    if m.get('schema') != 'whole_panorama_input_manifest_v1':
        raise RuntimeError('wrong input manifest schema')
    items = m['items']
    captures = list(dict.fromkeys(x['capture_key'] for x in items))
    if len(captures) != 320 or len(items) != 2560:
        raise RuntimeError('wrong frozen input population')
    if args.limit_captures is not None:
        if not 1 <= args.limit_captures <= 320:
            raise SystemExit('--limit-captures must be 1..320')
        captures = captures[:args.limit_captures]
        if args.output.name != f'canary_{args.limit_captures}':
            raise SystemExit('canary output directory basename must be canary_<limit-captures>')
    elif args.output.name.startswith('canary_'):
        raise SystemExit('full run must use a distinct non-canary output directory')
    selected = set(captures)
    items = [x for x in items if x['capture_key'] in selected]
    mod = parent_module()
    sources = [binding(PARENT), binding(Path(__file__))]
    sources += [binding(x) for x in mod.model_sources(args.model, args.weights)]
    if args.model == 'dino':
        sources += [binding(mod.DINOV3_HUB / 'dinov3/models/vision_transformer.py'),
                    binding(mod.DINOV3_HUB / 'dinov3/layers/patch_embed.py')]
    elif args.model == 'aim':
        sources += [binding(Path('/home/jubooz/anaconda3/envs/baukultur_vpr/lib/python3.11/site-packages/aim/v1/torch/layers.py'))]
    else:
        sources += [binding(ROOT / 'tools/vjepa2_repo/app/vjepa_2_1/models/utils/modules.py')]
    version_payload = {'model': args.model, 'manifest_sha256': sha_bytes(manifest_blob),
                       'sources': sources, 'selected_captures': captures, 'preprocess': 'full448x224_bicubic_roll8_v1'}
    version = sha_bytes(json.dumps(version_payload, sort_keys=True).encode())
    out = args.output / args.model
    feat_dir = out / 'features'
    feat_dir.mkdir(parents=True, exist_ok=True)
    run_path = out / 'run.json'
    if run_path.exists() and json.loads(run_path.read_text()).get('version_key') != version:
        raise RuntimeError('run-key conflict; choose another output directory')
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    props = torch.cuda.get_device_properties(device)
    if '4090' not in props.name:
        raise RuntimeError(f'expected dedicated RTX 4090 runner, got {props.name}')
    # CUDA indices are remapped by CUDA_VISIBLE_DEVICES; never join them to
    # nvidia-smi's physical-index rows. The runner pins one physical UUID.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    prop_uuid = str(getattr(props, 'uuid', ''))
    if visible.startswith('GPU-') and ',' not in visible:
        physical_uuid = visible
        if prop_uuid.startswith('GPU-') and prop_uuid != visible:
            raise RuntimeError('CUDA device UUID conflicts with pinned visible UUID')
    elif prop_uuid.startswith('GPU-'):
        physical_uuid = prop_uuid
    else:
        raise RuntimeError('physical GPU UUID unavailable; pin CUDA_VISIBLE_DEVICES=GPU-...')
    gpu = {'cuda_index': device.index if device.index is not None else torch.cuda.current_device(),
           'name': props.name, 'total_memory_bytes': props.total_memory,
           'uuid': physical_uuid, 'cuda_visible_devices': visible}
    run = {'schema': 'whole_panorama_extraction_run_v1', 'version_key': version,
           'model': args.model, 'status': 'in_progress', 'manifest': binding(args.input_manifest),
           'source_bindings': sources, 'selected_captures': len(captures), 'total_rows': len(items),
           'geometry': m['geometry'], 'normalization': {'mean': MEAN, 'std': STD,
           'dino_dtype': 'float32 normalize then bfloat16 forward',
           'aim_dtype': 'uint8 to bfloat16 /255 then normalize',
           'vjepa2_dtype': 'uint8 to float32 /255 then normalize; autocast bfloat16 forward'},
           'gpu': gpu, 'host': socket.gethostname(), 'torch_version': torch.__version__,
           'batch_max': args.batch, 'completed_rows': 0}
    atomic_json(run_path, run)
    t0 = time.monotonic()
    model, production = mod.load_encoder(args.model, device, args.weights)
    actual_patch_shapes = []
    def capture_patch_shape(_module, _inputs, output):
        if not actual_patch_shapes:
            actual_patch_shapes.append(list(output.shape))
    if args.model == 'dino':
        hook_module = model.patch_embed
    elif args.model == 'aim':
        hook_module = model.preprocessor.patchifier
    else:
        hook_module = model.patch_embed_img
    patch_hook = hook_module.register_forward_hook(capture_patch_shape)
    torch.cuda.synchronize(device)
    load_seconds = time.monotonic() - t0
    torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    completed = resumed = 0
    actual_input_shape = None
    for capture in captures:
        rows = [r for r in items if r['capture_key'] == capture]
        if len(rows) != 8 or [r['roll_px'] for r in rows] != list(ROLLS):
            raise RuntimeError(f'bad roll roster: {capture}')
        rgb = exact_rgb(rows[0]['source_file'], rows[0]['source_wh'])
        name = sha_bytes(capture.encode())[:24]
        fp = feat_dir / (name + '.npy')
        side = feat_dir / (name + '.json')
        if fp.exists() and side.exists():
            sc = json.loads(side.read_text())
            if (sc.get('version_key') == version and sc.get('capture_key') == capture
                    and sc.get('feature_sha256') == sha_file(fp)
                    and sc.get('source_sha256') == rows[0]['source_file']['sha256']
                    and sc.get('roll_px') == list(ROLLS)):
                a = np.load(fp, allow_pickle=False, mmap_mode='r')
                if a.shape == (8, DIMS[args.model]) and a.dtype == np.float32 and np.isfinite(a).all():
                    completed += 8
                    resumed += 8
                    continue
        capture_vectors = []
        capture_norms = []
        raster_hashes = []
        for begin in range(0, len(rows), args.batch):
            chunk = rows[begin:begin + args.batch]
            rasters = [roll_rgb(rgb, r['roll_px']) for r in chunk]
            x = torch.stack([preprocess(args.model, r, production, device) for r in rasters])
            if tuple(x.shape) != (len(chunk), 3, 224, 448):
                raise RuntimeError(f'incorrect actual full-frame tensor: {tuple(x.shape)}')
            if actual_input_shape is None:
                actual_input_shape = list(x.shape)
            with torch.inference_mode():
                if args.model == 'dino':
                    y = torch.nn.functional.normalize(model(x), p=2, dim=-1)
                elif args.model == 'aim':
                    y = production.embed_pooled(model, x)
                else:
                    y = production.embed_image_path(model, x)
            torch.cuda.synchronize(device)
            if not actual_patch_shapes:
                raise RuntimeError('patch embedding forward hook did not fire')
            shape = actual_patch_shapes[0]
            patch_count = shape[1] * shape[2] if args.model == 'dino' else shape[1]
            expected_patches = 512 if args.model == 'aim' else 392
            if patch_count != expected_patches:
                raise RuntimeError(f'unexpected actual patch count: {shape}, expected {expected_patches}')
            if y.shape != (len(chunk), DIMS[args.model]) or not bool(torch.isfinite(y).all()):
                raise RuntimeError(f'invalid {args.model} feature shape/finite values: {tuple(y.shape)}')
            norms = torch.linalg.vector_norm(y.float(), dim=1)
            if not bool(((norms > 0.95) & (norms < 1.05)).all()):
                raise RuntimeError(f'invalid unit feature norms: {norms.tolist()}')
            values = y.detach().float().cpu().numpy()
            for raster, vector, norm in zip(rasters, values, norms.tolist()):
                capture_vectors.append(np.array(vector, dtype=np.float32, copy=True, order='C'))
                capture_norms.append(float(norm))
                raster_hashes.append(sha_bytes(raster.tobytes()))
        if len(capture_vectors) != 8:
            raise RuntimeError('incomplete capture feature stack')
        matrix = np.stack(capture_vectors, axis=0).astype(np.float32, copy=True)
        tmp = fp.with_suffix('.npy.tmp')
        with tmp.open('wb') as f:
            np.save(f, matrix, allow_pickle=False)
        os.replace(tmp, fp)
        atomic_json(side, {'schema': 'whole_panorama_capture_features_v1',
                           'capture_key': capture, 'uid_rows': [r['uid'] for r in rows],
                           'version_key': version, 'source_sha256': rows[0]['source_file']['sha256'],
                           'rgb_sha256_rows': raster_hashes,
                           'feature_sha256': sha_file(fp), 'feature_bytes': fp.stat().st_size,
                           'shape': [8, DIMS[args.model]], 'dtype': 'float32',
                           'norm_rows': capture_norms, 'roll_px': list(ROLLS)})
        completed += 8
        run.update(completed_rows=completed, resumed_rows=resumed,
                   actual_model_input_shape=actual_input_shape,
                   actual_patch_embedding_output_shape=actual_patch_shapes[0] if actual_patch_shapes else None,
                   actual_patch_count=(actual_patch_shapes[0][1] * actual_patch_shapes[0][2]
                                       if args.model == 'dino' else actual_patch_shapes[0][1])
                   if actual_patch_shapes else None,
                   elapsed_seconds=time.monotonic() - start, load_seconds=load_seconds,
                   gpu_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                   gpu_peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
                   process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        atomic_json(run_path, run)
    run['status'] = 'complete'
    patch_hook.remove()
    atomic_json(run_path, run)
    print(json.dumps({'status': 'complete', 'model': args.model, 'rows': completed,
                      'resumed': resumed, 'run': str(run_path), 'version_key': version}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--source-manifest', required=True, type=Path)
    a.add_argument('--output', required=True, type=Path)
    b = sub.add_parser('extract')
    b.add_argument('--input-manifest', required=True, type=Path)
    b.add_argument('--output', required=True, type=Path)
    b.add_argument('--model', required=True, choices=tuple(DIMS))
    b.add_argument('--device', default='cuda:0')
    b.add_argument('--weights', type=Path)
    b.add_argument('--batch', type=int, default=4)
    b.add_argument('--limit-captures', type=int)
    args = p.parse_args()
    if args.command == 'prepare':
        prepare(args)
    else:
        extract(args)


if __name__ == '__main__':
    main()
