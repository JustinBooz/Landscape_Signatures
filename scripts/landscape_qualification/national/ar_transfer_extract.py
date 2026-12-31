#!/usr/bin/env python3
"""Finite authentic Apple/Google relationship transfer extraction.

Plan is metadata-only. Run requires explicit GPU admission and retains the full
Step-10 visual, positioned, teacher and graph records in four-view contexts.
Original images, existing descriptors and native 7B outputs are never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
from PIL import Image

import step9_crop_phase as crop
import step9_repeat_measure as repeat
import step9_relationship_complete as completion

REPO = Path(__file__).resolve().parents[3]
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231/extractor')
FILTERED = OUT / 'filtered_views.json'
ASSETS_RECEIPT = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/teacher_assets_mirror_verified.json')
ASSETS_RECEIPT_SHA = '6a5aea7a153d79d96f1707f634dcd0f4cc2fca44246eeffc4911515bf8c193e9'
SCHEMA = 'ar_transfer_extract/1'
LAYOUT_PHASES = {'A': (0.0, 45.0), 'B': (22.5, 67.5)}
CAPTURES = 354
FACES = 5664
MAX_META = 8 * 1024**2
INSTRUMENTS = (
    'scripts/landscape_qualification/national/step9_crop_phase.py',
    'scripts/landscape_qualification/national/step9_repeat_measure.py',
    'scripts/landscape_qualification/national/step9_relationship_complete.py',
    'scripts/landscape_qualification/national/graph_from_saved_measurements.py',
    'scripts/biel_visual_graph/teacher_local.py',
    'scripts/biel_visual_graph/teacher_worker.py',
    'scripts/cloud/biel/teacher_core.py',
    'scripts/cloud/biel/teacher_engine.py',
    'graph_pipeline/attention_lane/corpus_pass.py',
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def write_new(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise RuntimeError(f'Existing bound output differs: {path}')
        return
    tmp = path.with_name(path.name + '.part')
    if tmp.exists():
        raise RuntimeError(f'Unresolved partial output: {tmp}')
    with tmp.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def phase_name(phase: float) -> str:
    return f'p{int(round(phase * 10)):04d}'


def unit_dir(key: str, layout: str, phase: float) -> Path:
    return OUT / 'units' / digest(key.encode()) / layout / phase_name(phase)


def instrument_hashes() -> dict[str, str]:
    result = {}
    for name in (str(Path(__file__).resolve().relative_to(REPO)), *INSTRUMENTS):
        path = REPO / name
        if not path.is_file() or path.stat().st_size > 1_048_576:
            raise RuntimeError(f'Named source absent or oversized: {path}')
        result[name] = sha(path)
    return result


def filtered_rows(path: Path = FILTERED) -> tuple[dict, list[dict]]:
    if path.stat().st_size > MAX_META:
        raise ValueError('Filtered manifest oversized')
    raw = path.read_bytes()
    manifest = json.loads(raw)
    rows = manifest.get('rows')
    if (manifest.get('schema') != 'ar_transfer_filtered_views/1'
            or manifest.get('capture_count') != CAPTURES or manifest.get('face_count') != FACES
            or not isinstance(rows, list) or len(rows) != FACES
            or len(manifest.get('area_ids', [])) != 43):
        raise ValueError('Filtered population differs')
    groups = {}
    for row in rows:
        key, layout, phase, slot = (row.get('capture_key'), row.get('layout'),
                                    row.get('phase_deg'), row.get('slot'))
        if (not isinstance(key, str) or not key or layout not in LAYOUT_PHASES
                or phase not in LAYOUT_PHASES[layout] or slot not in range(4)
                or row.get('treatment') != 'authentic' or row.get('synthetic') is not False
                or row.get('full_support') is not True or row.get('full_supported_pixels') != 518**2
                or not isinstance(row.get('path'), str) or not Path(row['path']).is_absolute()
                or not isinstance(row.get('png_bytes'), int) or row['png_bytes'] <= 0
                or not isinstance(row.get('sha256'), str) or len(row['sha256']) != 64
                or not isinstance(row.get('rgb_sha256'), str) or len(row['rgb_sha256']) != 64
                or row.get('yaw_deg') != phase + 90 * slot
                or row.get('provider') not in ('apple', 'google')):
            raise ValueError(f'Invalid authentic view: {key}/{layout}/{phase}/{slot}')
        groups.setdefault((key, layout, phase), {})
        if slot in groups[(key, layout, phase)]:
            raise ValueError('Duplicate physical slot')
        groups[(key, layout, phase)][slot] = row
    if (len(groups) != CAPTURES * 4 or len({k for k, _, _ in groups}) != CAPTURES
            or any(set(slots) != set(range(4)) for slots in groups.values())):
        raise ValueError('Incomplete four-view contexts')
    return manifest, rows


def make_index(rows: list[dict]) -> dict:
    by_unit = {}
    for row in rows:
        key = (row['capture_key'], row['layout'], row['phase_deg'])
        by_unit.setdefault(key, []).append(row)
    units = []
    for (key, layout, phase), faces in sorted(by_unit.items()):
        faces = sorted(faces, key=lambda r: r['slot'])
        dest = unit_dir(key, layout, phase)
        units.append({'capture_key': key, 'provider': faces[0]['provider'],
                      'area_id': faces[0]['area_id'], 'layout': layout,
                      'phase_deg': phase, 'unit_dir': str(dest),
                      'input_path': str(dest / 'input.json'),
                      'visual_path': str(dest / 'visual.npz'),
                      'moments_path': str(dest / 'moments.npz'),
                      'receipt_path': str(dest / 'receipt.json'),
                      'faces': [{**r, 'graph_path': str(dest / f'f{r["slot"]}' / 'graph.json'),
                                 'teacher_path': str(dest / f'f{r["slot"]}' / 'teacher.npz'),
                                 'teacher_json_path': str(dest / f'f{r["slot"]}' / 'teacher.json')}
                                for r in faces]})
    return {'schema': SCHEMA + '_index', 'capture_count': CAPTURES,
            'face_count': FACES, 'unit_count': len(units), 'units': units}


def plan() -> dict:
    manifest, rows = filtered_rows()
    index = make_index(rows)
    filtered_sha = sha(FILTERED)
    source = manifest['source_views']
    if source['sha256'] != '31efd128ea93c4395dc1a7dd7ce92e46c54b0c66625981d6eed79c11e42cbc0f':
        raise ValueError('Authoritative view binding changed')
    if ASSETS_RECEIPT.stat().st_size > 1_048_576 or sha(ASSETS_RECEIPT) != ASSETS_RECEIPT_SHA:
        raise ValueError('Frozen Step10 teacher assets receipt changed')
    pilot_keys = sorted({u['capture_key'] for u in index['units'] if u['provider'] == 'apple'})[:1]
    pilot_keys += sorted({u['capture_key'] for u in index['units'] if u['provider'] == 'google'})[:1]
    plan_obj = {'schema': SCHEMA + '_plan', 'status': 'planned_unrun',
                'filtered_manifest': {'path': str(FILTERED), 'sha256': filtered_sha},
                'source_views': source, 'source_cohort': manifest['source_cohort'],
                'instrument_sha256': instrument_hashes(),
                'teacher_assets_receipt': {'path': str(ASSETS_RECEIPT), 'sha256': ASSETS_RECEIPT_SHA},
                'output_index_sha256': digest(canonical(index)),
                'pilot_capture_keys': pilot_keys,
                'population': {'captures': CAPTURES, 'areas': 43, 'apple': 187,
                               'google': 167, 'units': 1416, 'faces': FACES},
                'source': 'retained authentic 518px full-support perspective views only',
                'contexts': 'A 0/45 and B 22.5/67.5; four views per forward context',
                'precision': 'frozen teacher producer; original array dtypes, lossless NPZ',
                'policy': 'Step9 E-supported relationship completion, all four faces; unavailable values explicit',
                'retention': 'full visual, positioned moments, every teacher array/scalar, graph and identity',
                'gpu_access': 'requires separate coordinator admission',
                'resources': {'forecast_teacher_output_bytes': int(0.807 * 10**9 / 48 * CAPTURES * 2),
                              'max_output_bytes': 32 * 1024**3,
                              'disk_free_floor_bytes': 40 * 1024**3,
                              'mem_available_floor_bytes': 16 * 1024**3}}
    write_new(OUT / 'output_index.json', canonical(index))
    write_new(OUT / 'plan_draft.json', canonical(plan_obj))
    return {'status': 'planned_unrun', 'units': 1416, 'faces': FACES,
            'draft_sha256': sha(OUT / 'plan_draft.json'), 'output_index_sha256': sha(OUT / 'output_index.json')}


def freeze(protocol_path: Path) -> dict:
    if (OUT / 'plan.json').exists():
        raise RuntimeError('Plan already frozen')
    if not protocol_path.is_file() or protocol_path.stat().st_size > 1_048_576:
        raise ValueError('Named registration missing or oversized')
    draft = json.loads((OUT / 'plan_draft.json').read_bytes())
    if draft['instrument_sha256'] != instrument_hashes():
        raise RuntimeError('Instrument changed after draft')
    draft['status'] = 'frozen'
    draft['registration'] = {'path': str(protocol_path.resolve()), 'sha256': sha(protocol_path)}
    write_new(OUT / 'plan.json', canonical(draft))
    return {'status': 'frozen', 'plan_sha256': sha(OUT / 'plan.json'),
            'registration_sha256': draft['registration']['sha256']}


def planned() -> tuple[dict, dict]:
    plan_obj = json.loads((OUT / 'plan.json').read_bytes())
    index = json.loads((OUT / 'output_index.json').read_bytes())
    if (plan_obj.get('status') != 'frozen' or
            sha(Path(plan_obj['registration']['path'])) != plan_obj['registration']['sha256']
            or plan_obj['teacher_assets_receipt']['sha256'] != sha(ASSETS_RECEIPT)
            or plan_obj['filtered_manifest']['sha256'] != sha(FILTERED)
            or plan_obj['instrument_sha256'] != instrument_hashes()
            or plan_obj['output_index_sha256'] != sha(OUT / 'output_index.json')
            or index.get('unit_count') != 1416):
        raise RuntimeError('Frozen plan/source/instrument differs')
    return plan_obj, index


def check_admission(path: Path, plan_obj: dict, pilot: bool) -> dict:
    if not path.is_file() or path.stat().st_size > 1_048_576:
        raise ValueError('Explicit GPU admission file missing or oversized')
    admission = json.loads(path.read_bytes())
    expected = {'schema': 'ar_transfer_gpu_admission/1', 'status': 'admitted',
                'stage': 'pilot' if pilot else 'full',
                'plan_sha256': sha(OUT / 'plan.json'),
                'filtered_sha256': plan_obj['filtered_manifest']['sha256'],
                'output_index_sha256': plan_obj['output_index_sha256'],
                'protocol_sha256': plan_obj['registration']['sha256']}
    if any(admission.get(k) != v for k, v in expected.items()):
        raise RuntimeError('GPU admission does not bind this frozen stage/source/registration')
    if not pilot:
        path = OUT / 'pilot_independent_receipt.json'
        if not path.is_file() or path.stat().st_size > 1_048_576:
            raise RuntimeError('Independent pilot acceptance absent')
        receipt = json.loads(path.read_bytes())
        if (receipt.get('status') != 'passed'
                or receipt.get('plan_sha256') != expected['plan_sha256']
                or receipt.get('pilot_run_receipt_sha256') != sha(OUT / 'pilot_run_receipt.json')):
            raise RuntimeError('Independent pilot acceptance binding differs')
    return admission


def verify_source(face: dict) -> np.ndarray:
    path = Path(face['path'])
    if path.stat().st_size != face['png_bytes'] or sha(path) != face['sha256']:
        raise ValueError(f'View PNG changed: {path}')
    with Image.open(path) as image:
        if image.mode != 'RGB' or image.size != (518, 518):
            raise ValueError(f'View RGB/shape changed: {path}')
        rgb = np.asarray(image, np.uint8).copy()
    if digest(rgb.tobytes()) != face['rgb_sha256']:
        raise ValueError(f'Decoded view changed: {path}')
    return rgb


def make_input(unit: dict, plan_sha: str) -> tuple[dict, np.ndarray, list[dict]]:
    chws, teacher_rows = [], []
    for face in unit['faces']:
        rgb = verify_source(face)
        chws.append(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        teacher_rows.append({'observation_id': f'ar_transfer:{unit["capture_key"]}:{unit["layout"]}:yaw{face["yaw_deg"]:05.1f}',
                             'pixel_sha256': face['rgb_sha256'], 'generation': 'qualification_new',
                             'source': unit['provider'], 'fov_source': 'archive_manifest',
                             'stored_hfov_deg': 90.0, 'stored_width': 518, 'stored_height': 518,
                             'metadata_json': '{}', 'image_type': 'perspective_render',
                             'reference_camera_json': None, 'reference_pixel_sha256': None})
    inp = {'schema': SCHEMA + '_input', 'plan_sha256': plan_sha,
           'capture_key': unit['capture_key'], 'provider': unit['provider'],
           'area_id': unit['area_id'], 'layout': unit['layout'], 'phase_deg': unit['phase_deg'],
           'faces': unit['faces'], 'teacher_rows': teacher_rows,
           'view_source_sha256': json.loads((OUT / 'plan.json').read_bytes())['source_views']['sha256']}
    return inp, np.stack(chws), teacher_rows


def save_npz(path: Path, arrays: dict) -> str:
    if path.exists():
        raise RuntimeError(f'Unreceipted output exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    if tmp.exists():
        raise RuntimeError(f'Unresolved partial output: {tmp}')
    np.savez_compressed(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as z:
        if set(z.files) != set(arrays):
            raise ValueError('NPZ member mismatch')
        for key, value in arrays.items():
            if z[key].dtype != value.dtype or z[key].shape != value.shape or z[key].tobytes() != value.tobytes():
                raise ValueError(f'NPZ exact readback mismatch: {path}:{key}')
    with tmp.open('rb') as stream:
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return sha(path)


def policy_unit(visual: dict, unit: dict) -> dict:
    faces = []
    for slot in range(4):
        support = np.asarray(visual['support33'][slot])
        candidate = bool(np.asarray(visual['E'][slot]).sum() >= 8 and (support >= .5).sum() >= 8)
        faces.append({'mask_bits': {name: completion.hex_bits(visual[name][slot])
                                    for name in ('E', 'C', 'U', 'invalid')},
                      'eligible': candidate, 'native_support_count': int((support >= .5).sum())})
    return {'unit_id': f'{unit["capture_key"]}:{unit["layout"]}:{phase_name(unit["phase_deg"])}',
            'faces': faces}


def verify_unit(unit: dict, plan_sha: str, *, source: bool = False) -> None:
    dest = Path(unit['unit_dir'])
    receipt = json.loads((dest / 'receipt.json').read_bytes())
    inp = json.loads((dest / 'input.json').read_bytes())
    if (receipt.get('schema') != SCHEMA + '_unit' or receipt.get('status') != 'complete'
            or receipt.get('plan_sha256') != plan_sha or receipt.get('input_sha256') != sha(dest / 'input.json')
            or inp.get('capture_key') != unit['capture_key'] or inp.get('layout') != unit['layout']
            or inp.get('phase_deg') != unit['phase_deg']):
        raise ValueError(f'Unit receipt differs: {dest}')
    for field, name in [('visual_sha256', 'visual.npz'), ('moments_sha256', 'moments.npz')]:
        path = dest / name
        if sha(path) != receipt[field]:
            raise ValueError(f'Array hash differs: {path}')
        with np.load(path, allow_pickle=False) as z:
            for member in z.files:
                _ = z[member]
    for face, bound in zip(unit['faces'], receipt['faces']):
        folder = dest / f'f{face["slot"]}'
        for field, name in [('teacher_sha256', 'teacher.npz'),
                            ('teacher_json_sha256', 'teacher.json'), ('graph_sha256', 'graph.json')]:
            path = folder / name
            if sha(path) != bound[field]:
                raise ValueError(f'Face hash differs: {path}')
        with np.load(folder / 'teacher.npz', allow_pickle=False) as z:
            for member in z.files:
                _ = z[member]
        meta = json.loads((folder / 'teacher.json').read_bytes())
        graph = json.loads((folder / 'graph.json').read_bytes())
        if meta['input_face'] != face or graph['graph_status'] != bound['graph_status']:
            raise ValueError(f'Face metadata differs: {folder}')
        if source:
            verify_source(face)


def measure_unit(engine, unit: dict, plan_sha: str, card: dict) -> None:
    from graph_from_saved_measurements import graph_from_saved_measurements
    import torch
    dest = Path(unit['unit_dir'])
    if (dest / 'receipt.json').exists():
        verify_unit(unit, plan_sha, source=True)
        return
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f'Partial unit requires diagnosed cleanup: {dest}')
    began = time.monotonic()
    inp, chws, teacher_rows = make_input(unit, plan_sha)
    write_new(dest / 'input.json', canonical(inp))
    visual = crop.visual_four(engine, chws)
    torch.cuda.synchronize()
    moments = repeat.primary_moments(visual, unit['phase_deg'])
    visual_sha = save_npz(dest / 'visual.npz', visual)
    moment_sha = save_npz(dest / 'moments.npz', moments)
    policy = policy_unit(visual, unit)
    full = completion.policy_batch(engine, chws, teacher_rows, policy, all_four=True)
    completion.verify_batch(full, teacher_rows, policy, policy=True)
    torch.cuda.synchronize()
    faces = []
    for slot, result in enumerate(full):
        folder = dest / f'f{slot}'
        arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
        scalars = completion.json_scalar_form({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})
        teacher_sha = save_npz(folder / 'teacher.npz', arrays)
        teacher_json = {'result': scalars, 'input_face': unit['faces'][slot],
                        'card': card, 'policy': 'step9_E_supported_completion'}
        write_new(folder / 'teacher.json', canonical(teacher_json))
        graph = (graph_from_saved_measurements(result, result) if result['status'] == 'measured'
                 else {'graph_status': 'unavailable: E-supported teacher mask_excluded',
                       'observation_id': result['observation_id']})
        graph = completion.json_scalar_form(graph)
        write_new(folder / 'graph.json', canonical(graph))
        faces.append({'slot': slot, 'status': result['status'], 'teacher_sha256': teacher_sha,
                      'teacher_json_sha256': sha(folder / 'teacher.json'),
                      'graph_sha256': sha(folder / 'graph.json'), 'graph_status': graph['graph_status']})
    receipt = {'schema': SCHEMA + '_unit', 'status': 'complete', 'plan_sha256': plan_sha,
               'input_sha256': sha(dest / 'input.json'), 'capture_key': unit['capture_key'],
               'layout': unit['layout'], 'phase_deg': unit['phase_deg'],
               'visual_sha256': visual_sha, 'moments_sha256': moment_sha, 'faces': faces,
               'elapsed_seconds': time.monotonic() - began,
               'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated())}
    receipt['unit_output_bytes_before_receipt'] = sum(
        p.stat().st_size for p in (dest / 'input.json', dest / 'visual.npz', dest / 'moments.npz',
                                  *(dest / f'f{s}' / name for s in range(4)
                                    for name in ('teacher.npz', 'teacher.json', 'graph.json'))))
    write_new(dest / 'receipt.json', canonical(receipt))
    verify_unit(unit, plan_sha)


def select_units(plan_obj: dict, index: dict, pilot: bool) -> list[dict]:
    if not pilot:
        return index['units']
    keys = set(plan_obj['pilot_capture_keys'])
    units = [u for u in index['units'] if u['capture_key'] in keys]
    if len(keys) != 2 or len(units) != 8 or {u['provider'] for u in units} != {'apple', 'google'}:
        raise ValueError('Frozen two-capture pilot incomplete')
    return units


def mem_available() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def run(card: int, pilot: bool, admission_path: Path) -> dict:
    plan_obj, index = planned()
    plan_sha = sha(OUT / 'plan.json')
    coordinator_admission = check_admission(admission_path, plan_obj, pilot)
    units = select_units(plan_obj, index, pilot)
    remaining = [u for u in units if not Path(u['receipt_path']).exists()]
    output_bytes = 0
    for unit in units:
        if unit not in remaining:
            verify_unit(unit, plan_sha)
            output_bytes += json.loads(Path(unit['receipt_path']).read_bytes())['unit_output_bytes_before_receipt']
    if not remaining:
        return {'status': 'already_complete', 'units': len(units)}
    reserve = plan_obj['resources']['disk_free_floor_bytes']
    forecast_remaining = int(len(remaining) * 0.807 * 10**9 / (48 * 2))
    if shutil.disk_usage(OUT).free < forecast_remaining + reserve:
        raise RuntimeError('Insufficient physical disk headroom for full teacher retention')
    if mem_available() < plan_obj['resources']['mem_available_floor_bytes']:
        raise RuntimeError('Insufficient host memory headroom')
    teacher_dir = REPO / 'scripts/biel_visual_graph'
    sys.path.insert(0, str(teacher_dir))
    import teacher_local as TL
    from teacher_worker import assets_root
    lock, admission = TL.admit(card)
    engine = None
    started = time.monotonic()
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = admission['uuid']
        import torch
        torch.set_num_threads(4)
        assets, assets_receipt, cache = assets_root()
        if Path(assets_receipt).resolve() != ASSETS_RECEIPT.resolve() or sha(assets_receipt) != ASSETS_RECEIPT_SHA:
            raise RuntimeError('Qualified Step10 teacher asset binding changed')
        engine = TL.load_assets(assets, device='cuda:0', cpu_workers=4,
                                cache_root=cache, assets_receipt=assets_receipt, admission=admission)
        for i, unit in enumerate(remaining):
            if (i + 1) % 16 == 0:
                if shutil.disk_usage(OUT).free < reserve or mem_available() < plan_obj['resources']['mem_available_floor_bytes']:
                    raise RuntimeError('Physical disk or RAM floor reached before next unit')
            measure_unit(engine, unit, plan_sha, admission)
            output_bytes += json.loads(Path(unit['receipt_path']).read_bytes())['unit_output_bytes_before_receipt']
            if output_bytes > plan_obj['resources']['max_output_bytes']:
                raise RuntimeError('Registered teacher output allowance exceeded')
            progress = {'schema': SCHEMA + '_progress', 'stage': 'pilot' if pilot else 'full',
                        'completed_this_invocation': i + 1, 'requested_units': len(units),
                        'last_unit': unit['unit_dir'], 'elapsed_seconds': time.monotonic() - started,
                        'unit_output_bytes': output_bytes}
            progress_path = OUT / 'progress.json'
            tmp = progress_path.with_suffix('.tmp.json')
            tmp.write_bytes(canonical(progress))
            os.replace(tmp, progress_path)
        receipt = {'schema': SCHEMA + '_run', 'status': 'complete', 'plan_sha256': plan_sha,
                   'requested_units': len(units), 'completed_this_invocation': len(remaining),
                   'elapsed_seconds': time.monotonic() - started,
                   'assets_receipt_sha256': sha(assets_receipt), 'card': admission,
                   'coordinator_admission_sha256': sha(admission_path),
                   'coordinator_admission': coordinator_admission,
                   'unit_output_bytes_before_receipts': output_bytes,
                   'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                   'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated())}
        write_new(OUT / ('pilot_run_receipt.json' if pilot else 'run_receipt.json'), canonical(receipt))
        return receipt
    finally:
        if engine is not None:
            engine.close()
        lock.close()


def verify(pilot: bool) -> dict:
    plan_obj, index = planned()
    units = select_units(plan_obj, index, pilot)
    plan_sha = sha(OUT / 'plan.json')
    for unit in units:
        verify_unit(unit, plan_sha, source=False)
    return {'status': 'verified', 'units': len(units), 'faces': len(units) * 4}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('plan', 'freeze', 'run', 'verify'))
    parser.add_argument('--card', type=int, default=0)
    parser.add_argument('--pilot', action='store_true', help='Frozen first Apple plus first Google captures, both layouts')
    parser.add_argument('--protocol', type=Path, help='Registered protocol for freeze')
    parser.add_argument('--admission', type=Path, help='Exact stage GPU admission for run')
    args = parser.parse_args()
    if args.action == 'freeze' and args.protocol is None:
        parser.error('freeze requires --protocol')
    if args.action == 'run' and args.admission is None:
        parser.error('run requires --admission')
    result = (plan() if args.action == 'plan' else
              freeze(args.protocol) if args.action == 'freeze' else
              run(args.card, args.pilot, args.admission) if args.action == 'run' else
              verify(args.pilot))
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
