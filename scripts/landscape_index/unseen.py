#!/usr/bin/env python3
"""Bounded CPU inference of one new photograph in the frozen national model.

This consumes RGB, unlike national_pattern_parts (which reads existing sparse
codes). It does not insert an upload into the frozen population. The visual
tower is Meta's existing implementation, with only its vision weights loaded;
no unused text encoder is allocated. FP32 CPU inference is explicitly distinct
from the original TF32 CUDA corpus extraction and is not claimed bit-identical.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
OO = ROOT / 'scripts/one_off'
for p in (GP, OO, ROOT / 'scripts/landscape_index', ROOT / 'scripts/archive_ingestion', ROOT / 'tools/dinov3'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from national_review_photos import MODEL
from upload_cell_directions import build_cell_directions, RECONSTRUCTION_ATOL

RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
INSTRUMENT = RELEASE / 'production/axes' / MODEL
SNAPSHOT = Path('/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--dinov3_vitl16_dinotxt_vision_head_and_text_encoder/snapshots/182463bf05a7b7ecb3bd9b4bf2a026ccb4054931')
BACKBONE = SNAPSHOT / 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
HEAD = SNAPSHOT / 'dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth'
ROLES = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'
ROLE_HASH = '5e7c96b5df95f8ad5a243545ad96de8871ad6ea7fcf7523c7095570ab9498ee6'
ATOM_TERMS = GP / 'outputs_v2_vitl_sparse_atom_gram_20260925/release_terms/atom_terms.json'
ATOM_TERMS_HASH = 'b4595cfe8f1bfecf3265a8a0caaadc3b998e54e13a42d07fd5ba059b48400546'
STRUCTURE = Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
CONTRACT = 'national-upload-cpu-rgb-v3-cell-directions'
MAX_BYTES = 24 * 2**20
MAX_PIXELS = 40_000_000
BOUND_RUNTIME = {'torch': '2.12.0.dev20260401+cu128', 'numpy': '1.26.4',
                 'Pillow': '11.1.0', 'scipy': '1.17.1'}
DECODER_PYTHON = Path('/home/jubooz/anaconda3/envs/dinotxt/bin/python')
# The extraction environment's decoder matters: the same JPEG differed at
# 56,163 channel values under baukultur's Pillow 11.1 in the canonical probe.
# Keep the model in baukultur; isolate this lightweight extraction-environment
# decoder. Historical receipts do not establish its original library versions.
DECODER_BINDING = dict(pillow='12.3.0', libjpeg_turbo='3.1.4.1', webp='1.6.0',
    core_sha256='b55dc49c50e6bad027caa57e6d0f7d7e793993e4693cd8d80cec38dc102790ff',
    libraries={
        'libjpeg-31e2ca52.so.62.4.0': '6d7c754529b30aff22efaaf88ba02061714591702c03f297f00ccb32ee6d9d9a',
        'libpng16-abb096d5.so.16.58.0': '44f1d1d821c9b57cda2b32d4a278eeaa03bc9930ae9da0ec0f384c3daf165e12',
        'libwebp-51b0b3f7.so.7.2.0': '7df9ad3680dd09d756511334791c8c896207863816eb2910840e5fc4ae10028a',
        'libsharpyuv-0066295b.so.0.1.2': 'c2c5e89368b3bf9276a3cfea7e52ceb624db1c0c986c127169616219d5325807'})
COMPATIBILITY = dict(
    status='measured_numerical_difference', pattern_memberships='provisional',
    summary='New-photo scores use the frozen national model. Threshold matches are provisional: a known-original consistency probe changed 7 of 6,605 pattern memberships.',
    probe=dict(global_index=5674608, canonical_original_verified=True, photographs=1,
               profile_relative_l2_error=0.007389706333736174,
               profile_cosine=0.999972747173426,
               profile_max_absolute_error=0.0005995845063079333,
               support_changed_cells=0, archive_retained_cells=25,
               active_pole_differences=17, pair_membership_differences=7,
               archive_pair_memberships=139, new_pair_memberships=134,
               pair_candidates=6605),
    limitation='One previously exposed photograph, not unseen generalization, semantic validation or an error bound. Remaining CPU-versus-archive drift is measured; its full cause is not established.')


def _canonical_decode(blob):
    """Use the pinned extraction-environment decoder without loading torch."""
    script = '''
import hashlib, json, sys
from pathlib import Path
import PIL
from PIL import Image, features
sys.path.insert(0, sys.argv[1])
from extract_vitl_patch_stream import _decode
expected = json.loads(sys.argv[2])
libs = Path(PIL.__file__).parent.parent / 'pillow.libs'
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
actual = dict(pillow=PIL.__version__, libjpeg_turbo=features.version('libjpeg_turbo'),
              webp=features.version('webp'), core_sha256=digest(Image.core.__file__),
              libraries={name: digest(libs/name) for name in expected['libraries']})
if actual != expected:
    raise ValueError('Frozen image decoder runtime differs')
blob = sys.stdin.buffer.read(24*2**20+1)
if len(blob) > 24*2**20:
    raise ValueError('Image request bound exceeded')
_, chw = _decode((0, blob))
if chw is None or chw.shape != (3, 518, 518) or str(chw.dtype) != 'uint8':
    raise ValueError('Image could not be decoded')
sys.stdout.buffer.write(chw.tobytes())
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    try:
        child = subprocess.run([str(DECODER_PYTHON), '-c', script,
                                str(ROOT / 'scripts/archive_ingestion'), json.dumps(DECODER_BINDING)],
                               input=blob, capture_output=True, timeout=30, env=env, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError('Pinned national image decoder failed or is unavailable') from exc
    if len(child.stdout) != 3 * 518 * 518:
        raise ValueError('Pinned national decoder returned invalid pixels')
    return np.frombuffer(child.stdout, np.uint8).reshape(3, 518, 518).copy()


def sha(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _write(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def _signature(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def _asset(path, expected, algorithm='sha256'):
    before = _signature(path)
    actual = sha(path, algorithm)
    if actual != expected or _signature(path) != before:
        raise ValueError(f'Frozen inference asset differs: {path}')
    return dict(path=str(path), signature=before, algorithm=algorithm, digest=actual)


def provenance():
    runtime = {p: importlib.metadata.version(p) for p in BOUND_RUNTIME}
    if runtime != BOUND_RUNTIME:
        raise ValueError('CPU inference runtime differs from the measured consistency probe')
    inputs = json.loads((RELEASE / 'inputs.json').read_text())
    run = json.loads((GP / 'outputs_v2_vitl/run_manifest.json').read_text())
    structure = json.loads((STRUCTURE / 'INDEX_COMPLETE.json').read_text())
    assets = {
        'backbone': _asset(BACKBONE, run['model_shas']['backbone_sha1'], 'sha1'),
        'head': _asset(HEAD, run['model_shas']['head_sha1'], 'sha1'),
        'dictionary': _asset(inputs['dictionary_params']['path'], inputs['dictionary_params']['sha256']),
        'roles': _asset(ROLES, ROLE_HASH),
        'atom_terms': _asset(ATOM_TERMS, ATOM_TERMS_HASH),
        'thresholds': _asset(STRUCTURE / 'thresholds.npy', structure['thresholds']['sha256']),
    }
    # Digests independently measured for the live archive attribution probe.
    for name, path, digest in [
            ('state', INSTRUMENT / 'patch_state.pt', 'd7b004ccc1af18b562300d971c56323b68416317c051e8afbf9223a072245bce'),
            ('axes', INSTRUMENT / 'axes.npz', '48af656b81e4d8787be900145a847f69847b7abd48b9c8f0944783d48d2d8528')]:
        assets[name] = _asset(path, digest)
    modules = [Path(__file__), ROOT / 'scripts/landscape_index/upload_cell_directions.py',
               ROOT / 'scripts/archive_ingestion/extract_vitl_patch_stream.py',
               GP / 'interrogation/sae.py', OO / 'build_exterior_part_evidence_ledger.py',
               OO / 'build_exterior_mask_v1.py', OO / 'direct_atom_flat_codes.py', GP / 'explanatory_axes/multilevel/model.py',
               GP / 'explanatory_axes/multilevel/schema.py',
               GP / 'explanatory_axes/multilevel/score.py',
               GP / 'explanatory_axes/multilevel/geo_heads.py',
               ROOT / 'tools/dinov3/dinov3/hub/backbones.py',
               ROOT / 'tools/dinov3/dinov3/eval/text/vision_tower.py']
    return dict(contract=CONTRACT, model=MODEL, assets=assets,
                decoder=dict(python=str(DECODER_PYTHON), **DECODER_BINDING,
                             historical_runtime_identity_verified=False),
                source_modules={str(p.relative_to(ROOT)): sha(p) for p in modules},
                runtime=runtime,
                precision='CPU float32 visual tower and SAE; float64 frozen national solve',
                corpus_precision=run['precision'],
                scope='New-photo inference in frozen coordinates, not a new national observation or independent validation.')


def validate_result(result):
    """Reject malformed or non-finite cached profiles before returning them."""
    if result.get('model') != MODEL or result.get('status') not in ('complete', 'unsupported'):
        raise ValueError('Invalid cached inference generation or status')
    support = result['support']
    bits = int(result['usable_bits_hex'], 16)
    if not 0 <= bits < 2**64 or bits.bit_count() != result['n_usable']:
        raise ValueError('Cached support-bit count differs')
    if support['usable_bits_hex'] != result['usable_bits_hex'] or support['n_usable'] != result['n_usable']:
        raise ValueError('Cached support records disagree')
    if len(support['cell_status']) != 64 or sum(s == 'retained' for s in support['cell_status']) != result['n_usable']:
        raise ValueError('Cached regional support is invalid')
    if any((status == 'retained') != bool((bits >> cell) & 1) for cell, status in enumerate(support['cell_status'])):
        raise ValueError('Cached retained-cell positions differ from support bits')
    if result['status'] == 'complete':
        scores = np.asarray(result.get('scores'), dtype=np.float64)
        if scores.shape != (2112,) or not np.isfinite(scores).all() or not result['n_usable']:
            raise ValueError('Cached national profile is invalid')
    elif result.get('scores') is not None or result['n_usable']:
        raise ValueError('Unsupported image cannot have a profile')
    directions = result.get('cell_directions')
    if result.get('provenance', {}).get('contract') == CONTRACT and directions is None:
        raise ValueError('Cached upload lacks required cell directions')
    if directions is not None:
        if (not isinstance(directions, list) or len(directions) > 8
                or (result['status'] == 'unsupported' and directions)
                or (result['status'] == 'complete' and len(directions) != 8)):
            raise ValueError('Cached cell-direction list is invalid')
        seen_axes = set()
        for item in directions:
            axis = item['axis']
            if (not isinstance(axis, int) or not 0 <= axis < 2112 or axis in seen_axes
                    or item['axis_number'] != axis + 1
                    or item['support_bits_hex'] != result['usable_bits_hex']
                    or item['n_usable'] != result['n_usable']):
                raise ValueError('Cached cell-direction identity or support is invalid')
            seen_axes.add(axis)
            grid = item['cell_contributions']
            if not isinstance(grid, list) or len(grid) != 64:
                raise ValueError('Cached cell-direction grid is not 8×8')
            for cell, value in enumerate(grid):
                if bool((bits >> cell) & 1):
                    if not isinstance(value, (int, float)) or not np.isfinite(value):
                        raise ValueError('Cached retained cell has no finite contribution')
                elif value is not None:
                    raise ValueError('Cached cell-direction grid fills an excluded cell')
            terms = np.asarray([v for v in grid if v is not None], dtype=np.float64)
            sum_cells = float(terms.sum())
            offset, reconstructed, reported = (item['offset'], item['reconstructed_score'], item['score'])
            if (not all(isinstance(v, (int, float)) and np.isfinite(v)
                        for v in (offset, reconstructed, reported, item['sum_cells'],
                                  item['additive_error'], item['relative_magnitude']))
                    or item['relative_magnitude'] < 0
                    or abs(sum_cells - item['sum_cells']) > RECONSTRUCTION_ATOL
                    or abs(sum_cells + offset - reconstructed) > RECONSTRUCTION_ATOL
                    or abs(reconstructed - reported) > RECONSTRUCTION_ATOL
                    or abs(item['additive_error'] - (reconstructed - reported)) > RECONSTRUCTION_ATOL
                    or abs(reported - result['scores'][axis]) > RECONSTRUCTION_ATOL):
                raise ValueError('Cached cell-direction terms fail score reconciliation')
    if 'atoms' in result:
        atoms = result['atoms']
        if not isinstance(atoms, list) or len(atoms) > 24 or (result['status'] == 'unsupported' and atoms):
            raise ValueError('Cached atom payload is invalid')
        seen = set()
        for item in atoms:
            atom = item['atom_id']
            cells = item['top_cells']
            if (not isinstance(atom, int) or not 0 <= atom < 32768 or atom in seen
                    or item['id'] != f'a{atom}' or not isinstance(cells, list) or len(cells) > 8
                    or not 1 <= item['active_cells'] <= result['n_usable']):
                raise ValueError('Cached atom identity or support is invalid')
            seen.add(atom)
            for key in ('activation_sum', 'activation_max', 'activation_mean_retained'):
                value = item[key]
                if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                    raise ValueError('Cached atom activation is invalid')
            if any(not 0 <= c['cell'] < 64 or not ((bits >> c['cell']) & 1)
                   or not np.isfinite(c['activation']) or c['activation'] <= 0 for c in cells):
                raise ValueError('Cached atom cell is outside retained support')
            if 'cell_activations' in item:
                grid = item['cell_activations']
                if not isinstance(grid, list) or len(grid) != 64:
                    raise ValueError('Cached atom grid is not 8×8')
                for cell, value in enumerate(grid):
                    retained = bool((bits >> cell) & 1)
                    if retained:
                        if (not isinstance(value, (int, float)) or
                                not np.isfinite(value) or value < 0):
                            raise ValueError('Cached atom grid has invalid retained activation')
                    elif value is not None:
                        raise ValueError('Cached atom grid fills an excluded cell')
                positive = [v for v in grid if v is not None and v > 0]
                if (len(positive) != item['active_cells'] or
                        not np.isclose(sum(positive), item['activation_sum'], rtol=1e-6) or
                        not np.isclose(max(positive), item['activation_max'], rtol=1e-6)):
                    raise ValueError('Cached atom grid disagrees with sparse activation summary')
    return result


def describe_atoms(code, usable, roles, terms_asset, limit=24):
    """Actual sparse regional activations in retained cells, before axis projection.

    Sum and max are raw dictionary activations. They are descriptive within one
    photograph, not calibrated atom probabilities or landscape object labels.
    """
    if code.shape != (64, 32768) or np.asarray(usable).shape != (64,):
        raise ValueError('Unexpected regional atom lattice')
    if not 1 <= limit <= 24:
        raise ValueError('Invalid atom display bound')
    code = code.tocsr(copy=True)
    code.sum_duplicates()
    sums = np.zeros(32768, np.float64)
    maximum = np.zeros(32768, np.float32)
    counts = np.zeros(32768, np.int16)
    for cell in np.flatnonzero(usable):
        lo, hi = code.indptr[cell:cell + 2]
        ids, values = code.indices[lo:hi], code.data[lo:hi]
        positive = np.isfinite(values) & (values > 0)
        ids, values = ids[positive], values[positive]
        np.add.at(sums, ids, values.astype(np.float64))
        np.maximum.at(maximum, ids, values)
        np.add.at(counts, ids, 1)
    active = np.flatnonzero(sums > 0)
    selected = active[np.lexsort((active, -sums[active]))[:limit]]
    records = json.loads(Path(terms_asset['path']).read_text())
    if records.get('atoms') != len(records.get('records', [])):
        raise ValueError('Measured atom-term source is malformed')
    terms = {int(record['atom']): record for record in records['records']}
    output = []
    for atom in selected:
        cell_values = []
        grid = [0.0 if usable[cell] else None for cell in range(64)]
        for cell in np.flatnonzero(usable):
            row = code.getrow(int(cell))
            pos = np.searchsorted(row.indices, atom) if row.has_sorted_indices else -1
            if pos < len(row.indices) and pos >= 0 and row.indices[pos] == atom and row.data[pos] > 0:
                value = float(row.data[pos])
                grid[int(cell)] = value
                cell_values.append(dict(cell=int(cell), activation=value))
        cell_values.sort(key=lambda item: (-item['activation'], item['cell']))
        measured = terms.get(int(atom), {})
        evidence = [dict(term=str(t['term']), lift=float(t['lift']),
                         ci_lo=float(t['ci_lo']), ci_hi=float(t['ci_hi']),
                         n_fire=int(t['n_fire']))
                    for t in measured.get('terms', [])
                    if t['ci_lo'] > 1 and t['n_fire'] >= 20][:4]
        term_status = ('not_in_measured_window_panel' if not measured else
                       'measured_window_association' if evidence else 'no_qualified_window_terms')
        output.append(dict(id=f'a{int(atom)}', atom_id=int(atom),
                           activation_sum=float(sums[atom]),
                           activation_max=float(maximum[atom]),
                           activation_mean_retained=float(sums[atom] / np.count_nonzero(usable)),
                           active_cells=int(counts[atom]), top_cells=cell_values[:8],
                           cell_activations=grid,
                           role=str(roles.corrected_role.iloc[int(atom)]),
                           terms=evidence,
                           terms_status=term_status))
    return output


def crop_image(blob):
    """Canonical 518 centre-square geometry; preserve and report EXIF orientation.

    The historical decoder does not apply EXIF transforms. Applying it silently
    would change the input contract, so the upload record reports orientation.
    """
    from PIL import Image
    if len(blob) > MAX_BYTES:
        raise ValueError('Image exceeds the 24 MiB request bound')
    with Image.open(io.BytesIO(blob)) as im:
        if im.format not in ('JPEG', 'PNG', 'WEBP') or getattr(im, 'n_frames', 1) != 1:
            raise ValueError('Use a single JPEG, PNG or WebP image')
        w, h = im.size
        if w <= 0 or h <= 0 or w * h > MAX_PIXELS:
            raise ValueError('Image exceeds the 40 megapixel decode bound')
        orientation = int(im.getexif().get(274, 1))
        original_format = im.format
    scale = 518 / min(w, h)
    rw, rh = max(round(w * scale), 518), max(round(h * scale), 518)
    if rw * rh > MAX_PIXELS:
        raise ValueError('Centre-crop intermediate resize exceeds the 40 megapixel decode bound')
    chw = _canonical_decode(blob)
    if chw is None or chw.shape != (3, 518, 518):
        raise ValueError('Image cannot be decoded by the national crop operator')
    dx, dy = (rw - 518) // 2, (rh - 518) // 2
    geometry = dict(original_width=w, original_height=h, format=original_format,
                    exif_orientation=orientation, exif_transform_applied=False,
                    resized_width=rw, resized_height=rh,
                    crop_box_resized_pixels=[dx, dy, dx + 518, dy + 518],
                    crop_box_original_pixels=[dx / scale, dy / scale, (dx + 518) / scale, (dy + 518) / scale],
                    encoded_width=518, encoded_height=518, lattice=[8, 8],
                    rgb_sha256=hashlib.sha256(chw.tobytes()).hexdigest(),
                    decoder=dict(python=str(DECODER_PYTHON), **DECODER_BINDING),
                    rule='Resize shortest edge to 518 with PIL bicubic, then take the centre 518 square; original corpus framing.')
    if orientation != 1:
        geometry['orientation_notice'] = 'EXIF requests a transform; this score follows the stored pixel orientation. Rotate/export upright before scoring if this is unintended.'
    return chw, geometry


def _visual_tower(bound):
    import torch
    from dinov3.hub.backbones import dinov3_vitl16
    from dinov3.eval.text.vision_tower import build_vision_model
    # This is exactly the visual branch of the official DINO.txt hub constructor.
    # Head checkpoint includes a large unused text branch: mmap keeps it off RAM.
    bb = dinov3_vitl16(pretrained=False)
    bb.load_state_dict(torch.load(bound['backbone']['path'], map_location='cpu', weights_only=True, mmap=True), strict=True, assign=True)
    vm = build_vision_model(2048, None, True, 2, .3, True, True, 1, 'mean', False, backbone=bb)
    full = torch.load(bound['head']['path'], map_location='cpu', weights_only=True, mmap=True)
    prefix = 'visual_model.head.'
    head = {k[len(prefix):]: v for k, v in full.items() if k.startswith(prefix)}
    if not head or any(k.startswith('visual_model.') and not k.startswith(prefix) for k in full):
        raise ValueError('Unexpected visual head checkpoint layout')
    vm.head.load_state_dict(head, strict=True, assign=True)
    vm.eval().requires_grad_(False)
    return vm


def _rgb_to_codes(chw, bound):
    import torch
    import torch.nn.functional as F
    from extract_vitl_patch_stream import pool_operator, quantize_int8_np, dequantize_np
    from interrogation.sae import encode_csr
    vm = _visual_tower(bound)
    x = torch.from_numpy(chw[None]).float() / 255.
    mean = torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
    x = F.interpolate((x - mean) / std, size=(528, 528), mode='bicubic', align_corners=False)
    with torch.inference_mode():
        _, aligned, _ = vm(x)
        if tuple(aligned.shape) != (1, 1089, 1024):
            raise ValueError('Unexpected visual token lattice')
        region = (torch.from_numpy(pool_operator()) @ aligned.float())[0].numpy()
    del vm, aligned, x
    q, scale = quantize_int8_np(region)
    token = dequantize_np(q, scale)
    norms = np.linalg.norm(token, axis=1).astype(np.float16)
    unit = token / np.maximum(np.linalg.norm(token, axis=1, keepdims=True), 1e-6)
    params = torch.load(bound['dictionary']['path'], map_location='cpu', weights_only=True, mmap=True)
    meta = params['_meta']
    if meta['dict_size'] != 32768 or meta['k'] != 64 or meta['selector'] != 'batchtopk':
        raise ValueError('Unexpected frozen regional dictionary')
    code = encode_csr(params, iter([unit]), 64)
    # Match the persisted dictionary-code precision before masking and the solve.
    code.data = code.data.astype(np.float16).astype(np.float32)
    return code, norms, dict(region_tokens=64, visual_dimension=1024, atom_dimension=32768,
                             nonzero_codes=int(code.nnz), selector='frozen threshold',
                             threshold=float(meta['thresh_ema']), per_cell_nnz=np.diff(code.indptr).tolist())


def score_codes(code, norms, bound):
    """Frozen atom codes -> exterior support -> national coordinates, CPU only."""
    import pandas as pd
    import torch
    from build_exterior_part_evidence_ledger import shares
    from build_exterior_mask_v1 import decide, pack
    from explanatory_axes.multilevel import model as M
    from explanatory_axes.multilevel.schema import ViewBatch
    names = ('landscape-consistent', 'capture-consistent', 'mixed', 'tunnel-associated', 'weak or uncertain')
    roles = pd.read_parquet(bound['roles']['path']).sort_values('atom')
    if not np.array_equal(roles.atom.to_numpy(), np.arange(32768)):
        raise ValueError('Invalid regional atom-role order')
    role = np.asarray([names.index(v) for v in roles.corrected_role], np.uint8)
    mass = shares(code, role, np.isfinite(norms) & (norms > 0)).reshape(1, 64, 2)
    # Mask publication used a float16 evidence ledger; comparisons must use it.
    mass = mass.astype(np.float16).astype(np.float32)
    e, c, u, valid = decide(mass)
    from direct_atom_flat_codes import token_norms
    l2 = token_norms(code.indptr.astype(np.int64), code.data.astype(np.float32))
    usable = e[0] & (l2 > 0)
    bits = pack(usable[None])
    support = dict(usable_bits_hex=f'{int(bits[0]):016x}', n_usable=int(usable.sum()),
                   fraction=float(usable.mean()), cell_status=['retained' if usable[i] else 'zero_code' if e[0, i] else 'confound' if c[0, i] else 'unresolved' if u[0, i] else 'invalid' for i in range(64)],
                   nuisance_mass_share=[float(v) if np.isfinite(v) else None for v in mass[0, :, 0]],
                   landscape_mass_share=[float(v) if np.isfinite(v) else None for v in mass[0, :, 1]],
                   meaning='Frozen operational exterior mask; retained evidence is not a verified semantic label.')
    atom_source = dict(kind='measured caption-window associations on a fixed release panel',
                       source_sha256=bound['atom_terms']['digest'],
                       association='Terms are associated with windows carrying an atom; they are not verified object names.',
                       ranking='Positive dictionary activation summed over operationally retained 8×8 cells. This is a within-image display order, not a probability or population prevalence.',
                       cell_grid='64 row-major values for the exact 518×518 scored crop; index 8*row+column, top-left first. Zero is no activation in a retained cell; null is an operationally excluded cell. Values are raw dictionary activations, not probabilities.')
    if not usable.any():
        return dict(status='unsupported', reason='No retained nonzero regional codes; no national profile is defined.', support=support,
                    n_usable=0, usable_bits_hex=support['usable_bits_hex'], atoms=[], atom_source=atom_source,
                    cell_directions=[])
    atoms = describe_atoms(code, usable, roles, bound['atom_terms'])
    selected = code[usable].tocsr()
    selected.data = selected.data / np.repeat(l2[usable], np.diff(selected.indptr))
    batch = ViewBatch(rows=np.array([0], np.int64), capture=np.array([0], np.int64), omega=np.ones(1, np.float64),
                      n_cells=np.array([usable.sum()], np.int16), bits=bits, tok_view=np.zeros(usable.sum(), np.int32),
                      tok_cell=np.flatnonzero(usable).astype(np.int8), indptr=selected.indptr.astype(np.int64),
                      idx=selected.indices.astype(np.int32), val=selected.data.astype(np.float32), coords=None)
    batch.check()
    blob = torch.load(bound['state']['path'], map_location='cpu', weights_only=True, mmap=True)
    if blob.get('extra', {}).get('trial_hash') != MODEL:
        raise ValueError('Wrong frozen national state')
    state = M.state_from_dict(blob['state'], device='cpu')
    if (state.D, state.H, state.Q) != (32768, 2048, 64):
        raise ValueError('Unexpected national model dimensions')
    with np.load(bound['axes']['path'], allow_pickle=False) as axes:
        V = torch.as_tensor(np.asarray(axes['scene_V'], np.float64))
        mean = torch.as_tensor(np.asarray(axes['scene_mean'], np.float64))
    with torch.inference_mode():
        score = ((M.view_solve(batch, state, gemm=torch.float64) - mean) @ V)[0].numpy()
    if score.shape != (2112,) or not np.isfinite(score).all():
        raise ValueError('Invalid national image profile')
    thresholds = np.asarray(np.load(bound['thresholds']['path'], allow_pickle=False,
                                    mmap_mode='r')[1], dtype=np.float64)
    with torch.inference_mode():
        cell_directions = build_cell_directions(batch, state, V, mean, score,
                                                 thresholds, usable)
    return dict(status='complete', scores=score.tolist(), support=support,
                n_usable=support['n_usable'], usable_bits_hex=support['usable_bits_hex'],
                atoms=atoms, atom_source=atom_source, cell_directions=cell_directions,
                cell_direction_method=dict(lattice=[8, 8], indexing='row-major, index 8*row+column',
                    ranking='Eight largest absolute score / frozen active-tail threshold; raw signed terms are not normalized.',
                    meaning='Exact additive retained-cell contribution to each visual score with this observed footprint held fixed, plus training-centering offset. Not occlusion or deletion importance.',
                    excluded='null means no retained visual evidence; zero is a measured zero contribution.'),
                score_kind='visual-only frozen rotated 2112 coordinates; no GPS input',
                low_support=support['n_usable'] < 8)


def encode(path, output_dir):
    """Encode one local RGB file. Return a JSON-compatible result; cache by bytes.

    Call from a serialized worker, not an HTTP handler. No GPU is initialized.
    The output directory owns input crop/result artifacts, never source models.
    """
    started = time.monotonic()
    path, output_dir = Path(path), Path(output_dir)
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Expected one image file at most 24 MiB')
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    chw, geometry = crop_image(blob)
    output_dir.mkdir(parents=True, exist_ok=True)
    folder = output_dir
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prov = provenance()
        destination = folder / 'result.json'
        if destination.exists():
            old = json.loads(destination.read_text())
            if (old.get('provenance') == prov and old.get('input_sha256') == digest
                    and (folder / 'preview.jpg').is_file()
                    and sha(folder / 'preview.jpg') == old.get('crop_sha256')):
                validate_result(old)
                old['cache_hit'] = True
                old['request_seconds'] = time.monotonic() - started
                return old
        import torch
        from threadpoolctl import threadpool_limits
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('highest')
        available = next(int(l.split()[1]) * 1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
        if available < 8 * 2**30:
            raise ValueError('Need at least 8 GiB host memory available for bounded CPU image inference')
        with threadpool_limits(limits=2):
            from PIL import Image
            crop = folder / 'preview.jpg'
            # Preview compression is display-only; the model sees the exact CHW.
            Image.fromarray(chw.transpose(1, 2, 0)).save(crop, quality=94)
            t = time.monotonic()
            code, norms, diagnostics = _rgb_to_codes(chw, prov['assets'])
            rgb_seconds = time.monotonic() - t
            t = time.monotonic()
            result = score_codes(code, norms, prov['assets'])
            score_seconds = time.monotonic() - t
        for asset in prov['assets'].values():
            if _signature(asset['path']) != asset['signature']:
                raise ValueError('Inference asset changed while scoring')
        result.update(model=MODEL, provenance=prov, input_sha256=digest, crop=geometry,
                      compatibility=COMPATIBILITY,
                      crop_path=str(crop), crop_sha256=sha(crop), diagnostics=diagnostics,
                      cache_hit=False, timings=dict(rgb_to_sparse_seconds=rgb_seconds,
                      sparse_to_profile_seconds=score_seconds, total_seconds=time.monotonic() - started),
                      original_archive_identity=False,
                      interpretation='Measured model coordinates and operational retained parts of the displayed crop. Landscape meaning and geographic representativeness are not established by this inference.')
        validate_result(result)
        _write(destination, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=[2], default=2)
    args = parser.parse_args()
    result = encode(args.input, args.output)
    print(json.dumps({k: result[k] for k in ('status', 'input_sha256', 'model', 'cache_hit', 'timings') if k in result}), flush=True)


if __name__ == '__main__':
    main()
