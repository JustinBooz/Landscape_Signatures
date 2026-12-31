#!/usr/bin/env python3
"""Finite Step 10 Google panorama measurement pilot: plan -> run -> verify.

The coordinator freezes a 48-capture Step 9 eligibility-schema manifest. This
adapter measures the ViT-L/DINO.txt-head teacher lineage only; native DINOv3-7B
has its own producer and must use the same prepared faces in a separate stage.
No effect estimate, fit, or national validity claim is made here.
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
ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step10_pilot_20261231/measurement')
PHASES = (0, 45)
WIDTH = 1024
MAX_MANIFEST = 1_048_576
MAX_OUTPUT = 20 * 1024**3  # coordinator's pilot admission, not a user budget
MAX_RSS_KIB = 48 * 1024**2
MIN_MEM_KIB = 24 * 1024**2
MIN_DISK = 80 * 1024**3  # coordinator's pilot protocol reserve


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    with tmp.open('rb') as stream:
        os.fsync(stream.fileno())
    os.replace(tmp,path)


def source_manifest(path: Path) -> tuple[bytes, list[dict]]:
    if path.stat().st_size > MAX_MANIFEST:
        raise ValueError('Frozen pilot manifest exceeds 1 MiB')
    raw = path.read_bytes()
    obj = json.loads(raw)
    if obj.get('schema') != 'step9_repeat_measure_manifest/1':
        raise ValueError('Pilot requires Step 9 repeat eligibility schema')
    captures = obj.get('captures')
    if not isinstance(captures, list) or len(captures) != 48:
        raise ValueError('Pilot requires exactly 48 frozen captures')
    keys = set()
    for row in captures:
        key = row.get('key')
        src = row.get('source_file', {})
        meta = row.get('metadata_record_binding', {})
        wh = row.get('source_wh')
        if (not isinstance(key, str) or not key.startswith('google:') or key in keys
                or row.get('eligibility', {}).get('status') != 'accepted'
                or not isinstance(row['eligibility'].get('reason'), str)
                or row.get('needed_widths') != [WIDTH]
                or not isinstance(wh, list) or len(wh) != 2
                or wh[0] not in (1024, 1664) or wh[1] * 2 != wh[0]
                or not isinstance(src.get('path'), str) or not Path(src['path']).is_absolute()
                or not isinstance(src.get('bytes'), int) or not 0 < src['bytes'] <= 64*1024**2
                or not repeat.is_sha(src.get('sha256'))
                or not isinstance(meta.get('path'), str) or not repeat.is_sha(meta.get('sha256'))):
            raise ValueError(f'Pilot source/eligibility contract invalid: {key}')
        keys.add(key)
    return raw, captures


def planned() -> tuple[dict, list[dict]]:
    plan_path = ROOT/'plan.json'
    plan = json.loads(plan_path.read_text())
    path = Path(plan['manifest_path'])
    raw, rows = source_manifest(path)
    if (sha_bytes(raw) != plan['manifest_sha256'] or
            plan['capture_keys'] != [r['key'] for r in rows] or
            plan['instrument_sha256'] != instrument_hashes()):
        raise RuntimeError('Frozen pilot plan/source/instrument changed')
    return plan, rows


def instrument_hashes() -> dict:
    files = [Path(__file__), Path(crop.__file__), Path(repeat.__file__),
             Path(completion.__file__), REPO/'scripts/landscape_qualification/national/broadening_b_projection.py',
             REPO/'scripts/landscape_qualification/national/panorama_geometry.py',
             REPO/'scripts/landscape_qualification/national/graph_from_saved_measurements.py',
             REPO/'scripts/biel_visual_graph/teacher_local.py',
             REPO/'scripts/biel_visual_graph/teacher_worker.py',
             REPO/'scripts/cloud/biel/teacher_core.py']
    out = {}
    for path in files:
        if not path.is_file() or path.stat().st_size > 1_048_576:
            raise RuntimeError(f'Named instrument source missing/oversized: {path}')
        out[str(path)] = sha_file(path)
    return out


def proc_io() -> dict:
    values = {}
    for line in Path('/proc/self/io').read_text().splitlines():
        key, value = line.split(':', 1)
        values[key] = int(value)
    return values


def diskstats() -> dict:
    # Whole-device counters include other host work; report them as context only.
    out = {}
    for line in Path('/proc/diskstats').read_text().splitlines():
        fields = line.split()
        name = fields[2]
        if name.startswith(('sd', 'nvme')) and len(fields) >= 10:
            out[name] = {'read_bytes': int(fields[5])*512,
                         'write_bytes': int(fields[9])*512}
    return out


def delta(start: dict, end: dict) -> dict:
    return {k: end[k]-start[k] for k in start.keys() & end.keys()}


def resource_snapshot(*, output_check: bool = False) -> dict:
    ROOT.mkdir(parents=True, exist_ok=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    free = shutil.disk_usage(ROOT).free
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    if rss > MAX_RSS_KIB or free < MIN_DISK or available < MIN_MEM_KIB:
        raise RuntimeError('Pilot physical memory/disk guard exceeded')
    output = None
    if output_check:
        output = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if output > MAX_OUTPUT:
            raise RuntimeError('Pilot 20 GiB new-output admission exceeded')
    return {'peak_rss_bytes': rss*1024, 'mem_available_bytes': available*1024,
            'disk_free_bytes': free, 'output_bytes': output}


def unit_path(key: str, phase: int) -> Path:
    return ROOT/'units'/sha_bytes(key.encode())/'w1024'/f'p{phase:03d}'


def verify_npz(path: Path, expected: dict) -> None:
    with np.load(path, allow_pickle=False) as opened:
        if set(opened.files) != set(expected):
            raise ValueError(f'Closed array key mismatch: {path}')
        for key, value in expected.items():
            actual = opened[key]
            if actual.dtype != value.dtype or actual.shape != value.shape or actual.tobytes() != value.tobytes():
                raise ValueError(f'Closed array byte mismatch: {path}:{key}')


def save_verified(path: Path, arrays: dict) -> str:
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    with tmp.open('rb') as stream:
        os.fsync(stream.fileno())
    verify_npz(tmp, arrays)
    os.replace(tmp, path)
    return sha_file(path)


def prepare_capture(row: dict, plan_sha: str) -> dict:
    started = time.monotonic()
    source = row['source_file']
    path = Path(source['path'])
    if path.stat().st_size != source['bytes'] or sha_file(path) != source['sha256']:
        raise ValueError(f'Original panorama binding changed: {row["key"]}')
    meta = row['metadata_record_binding']
    mp = Path(meta['path'])
    if not mp.is_file() or sha_file(mp) != meta['sha256']:
        raise ValueError(f'Metadata record binding changed: {row["key"]}')
    with Image.open(path) as image:
        native = np.asarray(image.convert('RGB'), np.uint8).copy()
    w, h = row['source_wh']
    if native.shape != (h, w, 3):
        raise ValueError('Original panorama dimensions changed')
    rgb = native if w == WIDTH else np.asarray(
        Image.fromarray(native).resize((WIDTH, WIDTH//2), Image.Resampling.BOX), np.uint8)
    rgb_sha = sha_bytes(rgb.tobytes())
    for phase in PHASES:
        dest = unit_path(row['key'], phase)
        inp_path = dest/'input.json'
        if inp_path.exists():
            inp = json.loads(inp_path.read_text())
            if (inp.get('plan_sha256') != plan_sha or inp.get('capture_key') != row['key']
                    or inp.get('angular_source_rgb_sha256') != rgb_sha):
                raise RuntimeError(f'Prepared input differs: {dest}')
            verify_faces(inp)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        faces = []
        for slot, yaw0 in enumerate(crop.FACE_YAWS):
            yaw = yaw0+phase
            pixels, support, _ = crop.render(rgb, np.ones((WIDTH//2, WIDTH), bool), crop.SIDE, yaw)
            if not support.all():
                raise ValueError('Full panorama render has incomplete support')
            face_path = dest/f'f{slot}.png'
            if face_path.exists():
                raise RuntimeError(f'Unreceipted face exists: {face_path}')
            tmp = dest/f'f{slot}.tmp.png'
            Image.fromarray(pixels).save(tmp)
            with tmp.open('rb') as stream:
                os.fsync(stream.fileno())
            os.replace(tmp, face_path)
            faces.append({'slot':slot, 'yaw_deg':yaw, 'path':str(face_path),
                          'rgb_sha256':sha_bytes(pixels.tobytes()),
                          'support_pixels':int(support.sum()), 'source_width':WIDTH})
        inp = {'schema':'step9_repeat_measure_input/1', 'plan_sha256':plan_sha,
               'capture_key':row['key'], 'source_path':str(path),
               'source_sha256':source['sha256'], 'angular_source_rgb_sha256':rgb_sha,
               'width_height':[WIDTH,WIDTH//2], 'phase_deg':phase, 'faces':faces,
               'metadata_record_binding':meta,
               'source_reduction':'original RGB; Pillow BOX to 1024x512 only for native 1664x832'}
        atomic_json(inp_path, inp)
        verify_faces(inp)
    return {'capture_key':row['key'], 'source_bytes':source['bytes'],
            'native_width':w, 'prepare_seconds_including_source_hash_decode_render_readback':time.monotonic()-started,
            'prepared_face_file_bytes':sum((unit_path(row['key'],phase)/f'f{slot}.png').stat().st_size
                                            for phase in PHASES for slot in range(4))}


def verify_faces(inp: dict) -> None:
    if len(inp['faces']) != 4:
        raise ValueError('Expected four-view batch')
    for slot, face in enumerate(inp['faces']):
        if face['slot'] != slot:
            raise ValueError('Face slot changed')
        with Image.open(face['path']) as image:
            rgb = np.asarray(image.convert('RGB'), np.uint8)
        if rgb.shape != (crop.SIDE,crop.SIDE,3) or sha_bytes(rgb.tobytes()) != face['rgb_sha256']:
            raise ValueError(f'Prepared face readback differs: {face["path"]}')


def policy_unit(visual: dict, key: str, phase: int) -> dict:
    faces = []
    for slot in range(4):
        masks = {name: completion.hex_bits(visual[name][slot]) for name in ('E','C','U','invalid')}
        support = np.asarray(visual['support33'][slot])
        candidate = bool(np.asarray(visual['E'][slot]).sum() >= 8 and (support >= .5).sum() >= 8)
        faces.append({'mask_bits':masks, 'eligible':candidate,
                      'native_support_count':int((support >= .5).sum())})
    return {'unit_id':f'{key}:p{phase:03d}', 'faces':faces}


def measure_unit(engine, row: dict, phase: int, plan_sha: str, admission: dict) -> None:
    from graph_from_saved_measurements import graph_from_saved_measurements
    dest = unit_path(row['key'], phase)
    inp_path = dest/'input.json'
    inp = json.loads(inp_path.read_text())
    if inp['plan_sha256'] != plan_sha or inp['capture_key'] != row['key']:
        raise ValueError('Prepared unit changed')
    done = dest/'receipt.json'
    if done.exists():
        verify_unit(dest)
        return
    started = time.monotonic()
    chws, rows = crop.load_four(inp)
    decode_seconds = time.monotonic()-started
    t = time.monotonic()
    visual = crop.visual_four(engine, chws)
    import torch
    torch.cuda.synchronize()
    visual_seconds = time.monotonic()-t
    t = time.monotonic()
    moments = repeat.primary_moments(visual, phase)
    moment_seconds = time.monotonic()-t
    t = time.monotonic()
    visual_sha = save_verified(dest/'visual.npz', visual)
    moments_sha = save_verified(dest/'moments.npz', moments)
    visual_moment_write_readback_seconds = time.monotonic()-t
    unit = policy_unit(visual, row['key'], phase)
    t = time.monotonic()
    full = completion.policy_batch(engine, chws, rows, unit, all_four=True)
    completion.verify_batch(full, rows, unit, policy=True)
    torch.cuda.synchronize()
    teacher_forward_seconds = time.monotonic()-t
    statuses = []
    face_files = []
    graph_seconds = 0.0
    teacher_write_readback_seconds = 0.0
    uncompressed_array_bytes = sum(v.nbytes for v in visual.values())+sum(v.nbytes for v in moments.values())
    for slot, result in enumerate(full):
        # Preserve every teacher array even if the graph is unavailable.
        face_dir = dest/f'f{slot}'
        face_dir.mkdir(exist_ok=True)
        arrays = {k:v for k,v in result.items() if isinstance(v,np.ndarray)}
        scalars = {k:v for k,v in result.items() if not isinstance(v,np.ndarray)}
        scalars = completion.json_scalar_form(scalars)
        uncompressed_array_bytes += sum(v.nbytes for v in arrays.values())
        t = time.monotonic()
        teacher_sha = save_verified(face_dir/'teacher.npz', arrays)
        atomic_json(face_dir/'teacher.json', {'result':scalars, 'input_face':inp['faces'][slot],
                                               'card':admission, 'policy':'step9_E_supported_completion'})
        if json.loads((face_dir/'teacher.json').read_text())['result'] != scalars:
            raise ValueError('Teacher metadata readback differs')
        teacher_write_readback_seconds += time.monotonic()-t
        t = time.monotonic()
        graph = (graph_from_saved_measurements(result,result) if result['status']=='measured'
                 else {'graph_status':'unavailable: E-supported teacher mask_excluded',
                       'observation_id':result['observation_id']})
        graph_seconds += time.monotonic()-t
        t = time.monotonic()
        graph = completion.json_scalar_form(graph)
        atomic_json(face_dir/'graph.json', graph)
        if json.loads((face_dir/'graph.json').read_text()) != graph:
            raise ValueError('Graph readback differs')
        teacher_write_readback_seconds += time.monotonic()-t
        statuses.append(result['status'])
        face_files.append({'slot':slot, 'teacher_sha256':teacher_sha,
                           'teacher_json_sha256':sha_file(face_dir/'teacher.json'),
                           'graph_sha256':sha_file(face_dir/'graph.json'),
                           'graph_status':graph['graph_status']})
    torch.cuda.synchronize()
    output_file_bytes = sum(p.stat().st_size for p in dest.rglob('*') if p.is_file())
    atomic_json(done, {'schema':'step10_pilot_unit/1', 'status':'complete',
                       'plan_sha256':plan_sha, 'input_sha256':sha_file(inp_path),
                       'capture_key':row['key'], 'phase_deg':phase,
                       'visual_sha256':visual_sha, 'moments_sha256':moments_sha,
                       'faces':face_files, 'statuses':statuses,
                       'stage_seconds':{'prepared_face_decode':decode_seconds,'visual_forward':visual_seconds,
                                        'moment_consumer':moment_seconds,
                                        'visual_moment_write_and_exact_readback':visual_moment_write_readback_seconds,
                                        'teacher_forward_and_policy':teacher_forward_seconds,
                                        'graph_consumer':graph_seconds,
                                        'teacher_graph_write_and_exact_readback':teacher_write_readback_seconds},
                       'uncompressed_array_payload_bytes':uncompressed_array_bytes,
                       'unit_file_bytes_before_receipt':output_file_bytes,
                       'elapsed_seconds_including_readback':time.monotonic()-started,
                       'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                       'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),
                       'peak_cuda_reserved_bytes':int(torch.cuda.max_memory_reserved())})


def verify_unit(dest: Path) -> None:
    rec = json.loads((dest/'receipt.json').read_text())
    inp = json.loads((dest/'input.json').read_text())
    if (rec['status'] != 'complete' or rec['input_sha256'] != sha_file(dest/'input.json')
            or rec['capture_key'] != inp['capture_key'] or rec['phase_deg'] != inp['phase_deg']):
        raise ValueError(f'Unit receipt binding differs: {dest}')
    verify_faces(inp)
    for name,field in [('visual.npz','visual_sha256'), ('moments.npz','moments_sha256')]:
        if sha_file(dest/name) != rec[field]:
            raise ValueError(f'Unit artifact hash differs: {dest/name}')
        with np.load(dest/name, allow_pickle=False) as z:
            for key in z.files:
                _ = z[key]  # force all compressed members through lossless decoder
    for face in rec['faces']:
        folder = dest/f"f{face['slot']}"
        for name,field in [('teacher.npz','teacher_sha256'),('teacher.json','teacher_json_sha256'),
                           ('graph.json','graph_sha256')]:
            if sha_file(folder/name) != face[field]:
                raise ValueError(f'Face artifact hash differs: {folder/name}')
        with np.load(folder/'teacher.npz', allow_pickle=False) as z:
            for key in z.files:
                _ = z[key]
        json.loads((folder/'teacher.json').read_text())
        json.loads((folder/'graph.json').read_text())


def plan(manifest: Path) -> None:
    if (ROOT/'plan.json').exists():
        raise FileExistsError('Pilot plan already frozen')
    raw, rows = source_manifest(manifest)
    resource_snapshot()
    atomic_json(ROOT/'plan.json', {'schema':'step10_pilot_plan/1', 'status':'frozen',
                'manifest_path':str(manifest.resolve()), 'manifest_sha256':sha_bytes(raw),
                'capture_keys':[r['key'] for r in rows], 'width':WIDTH,
                'phase_degrees':PHASES, 'capture_count':48, 'face_count':384,
                'policy':'Step9 E-supported relationship completion; strict historical results remain distinct',
                'lineage':'ViT-L DINO.txt aligned head, national sparse code, layer12/18 CLS attention, Biel teacher graph',
                'instrument_sha256':instrument_hashes(),
                'limits':{'new_output_bytes':MAX_OUTPUT,'peak_rss_bytes':MAX_RSS_KIB*1024,
                          'mem_available_reserve_bytes':MIN_MEM_KIB*1024,'disk_free_reserve_bytes':MIN_DISK}})


def run(card: int) -> None:
    if (ROOT/'run_receipt.json').exists():
        raise RuntimeError('Completed pilot run exists; use verify instead of repeating setup')
    start = time.monotonic()
    io0, disk0 = proc_io(), diskstats()
    _, rows = planned()
    plan_sha = sha_file(ROOT/'plan.json')
    resource_snapshot(output_check=True)
    prep_start = time.monotonic()
    capture_preparation = []
    for row in rows:
        capture_preparation.append(prepare_capture(row, plan_sha))
        resource_snapshot(output_check=True)
    prepare_seconds = time.monotonic()-prep_start
    io_prepared, disk_prepared = proc_io(), diskstats()
    # Import the exact frozen teacher runtime only after GPU admission.
    teacher = REPO/'scripts/biel_visual_graph'
    sys.path.insert(0,str(teacher))
    import teacher_local as TL
    from teacher_worker import assets_root
    admission_start = time.monotonic()
    lock, admission = TL.admit(card)
    engine = None
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = admission['uuid']
        import torch
        torch.set_num_threads(4)
        assets, assets_receipt, cache = assets_root()
        load_start = time.monotonic()
        engine = TL.load_assets(assets, device='cuda:0', cpu_workers=4,
                                cache_root=cache, assets_receipt=assets_receipt, admission=admission)
        torch.cuda.synchronize()
        io_loaded, disk_loaded = proc_io(), diskstats()
        startup = {'admission_seconds':load_start-admission_start,
                   'asset_model_load_seconds':time.monotonic()-load_start,
                   'assets_path':str(assets), 'assets_receipt_path':str(assets_receipt),
                   'assets_receipt_sha256':sha_file(assets_receipt), 'card':admission,
                   'process_io_delta_bytes':delta(io_prepared,io_loaded),
                   'host_diskstats_delta_bytes':{k:delta(disk_prepared[k],disk_loaded[k])
                                                for k in disk_prepared.keys() & disk_loaded.keys()},
                   'os_cache_state':'uncontrolled; process I/O and disk counters are observed, not cold-cache estimates'}
        startup['runtime_versions'] = {'python':sys.version.split()[0], 'numpy':np.__version__,
                                       'pillow':Image.__version__, 'torch':torch.__version__}
        measure_start = time.monotonic()
        for row in rows:
            for phase in PHASES:
                measure_unit(engine,row,phase,plan_sha,admission)
                resource_snapshot(output_check=True)
        measure_seconds = time.monotonic()-measure_start
        io_measured, disk_measured = proc_io(), diskstats()
        verify_start = time.monotonic()
        for row in rows:
            for phase in PHASES:
                verify_unit(unit_path(row['key'],phase))
        verify_seconds = time.monotonic()-verify_start
        resources = resource_snapshot(output_check=True)
        io1, disk1 = proc_io(), diskstats()
        atomic_json(ROOT/'run_receipt.json', {'schema':'step10_pilot_run/1', 'status':'complete',
                   'plan_sha256':plan_sha, 'capture_count':len(rows), 'face_count':len(rows)*8,
                   'width':WIDTH, 'phases':PHASES, 'startup':startup,
                   'prepare_seconds':prepare_seconds, 'measurement_seconds':measure_seconds,
                   'capture_preparation':capture_preparation,
                   'final_readback_seconds':verify_seconds,
                   'elapsed_seconds_including_startup_and_readback':time.monotonic()-start,
                   'process_io_delta_bytes':delta(io0,io1),
                   'stage_process_io_delta_bytes':{
                       'prepare':delta(io0,io_prepared),
                       'startup':delta(io_prepared,io_loaded),
                       'measurement':delta(io_loaded,io_measured),
                       'final_readback':delta(io_measured,io1)},
                   'host_diskstats_delta_bytes':{k:delta(disk0[k],disk1[k]) for k in disk0.keys() & disk1.keys()},
                   'stage_host_diskstats_delta_bytes':{
                       'prepare':{k:delta(disk0[k],disk_prepared[k]) for k in disk0.keys() & disk_prepared.keys()},
                       'measurement':{k:delta(disk_loaded[k],disk_measured[k]) for k in disk_loaded.keys() & disk_measured.keys()},
                       'final_readback':{k:delta(disk_measured[k],disk1[k]) for k in disk_measured.keys() & disk1.keys()}},
                   'diskstats_scope':'whole host devices; concurrent work included; sector counters may include cache effects',
                   'resources':resources, 'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),
                   'peak_cuda_reserved_bytes':int(torch.cuda.max_memory_reserved())})
    finally:
        if engine is not None:
            engine.close()
        lock.close()


def verify() -> None:
    _, rows = planned()
    for row in rows:
        for phase in PHASES:
            verify_unit(unit_path(row['key'],phase))
    receipt = json.loads((ROOT/'run_receipt.json').read_text())
    if (receipt['status'] != 'complete' or receipt['plan_sha256'] != sha_file(ROOT/'plan.json')
            or receipt['face_count'] != len(rows)*8):
        raise ValueError('Pilot run receipt mismatch')
    print(json.dumps({'status':'verified','captures':len(rows),'faces':len(rows)*8}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['plan','run','verify'])
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--card', type=int, default=1)
    args = ap.parse_args()
    if args.command == 'plan':
        if args.manifest is None:
            ap.error('plan requires --manifest')
        plan(args.manifest)
    elif args.command == 'run':
        run(args.card)
    else:
        verify()


if __name__ == '__main__':
    main()
