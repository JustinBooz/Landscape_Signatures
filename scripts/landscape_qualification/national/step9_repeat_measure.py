#!/usr/bin/env python3
"""Capture-level Step 9 eight-view measurement adapter.

Operations are explicit: plan -> prepare -> run. Only a frozen, reviewed
eligibility manifest can enter plan. No command starts another campaign.

Manifest schema (example structure, not an example capture or result):
{
  "schema": "step9_repeat_measure_manifest/1",
  "captures": [{
    "key": "<provider:source-id>",
    "source_file": {"path": "<absolute local image>", "bytes": 0,
                    "sha256": "<64 lowercase hex>"},
    "source_wh": [1024, 512], "needed_widths": [1024],
    "eligibility": {"status": "accepted", "reason": "<review reason>"},
    "metadata_record_binding": {"path": "<frozen metadata>",
                                "sha256": "<64 lowercase hex>"}
  }]
}
Rejected rows remain in the manifest with a reason and are never extracted.
The 1024 tier is permitted only with at least 1024 native source pixels across;
512 remains a separate tier and is requested per capture by the manifest.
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

import step9_crop_phase as base


REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/measurement')
PHASES = (0, 45)
WIDTHS = (512, 1024)
OUTPUT_FORECAST = 16 * 1024**3
OUTPUT_LIMIT = 64 * 1024**3
MIN_DISK_FREE = 40 * 1024**3
MIN_MEM_AVAILABLE_KIB = 24 * 1024**2
MAX_RSS_KIB = 48 * 1024**2
MAX_SOURCE_BYTES = 64 * 1024**2
INSTRUMENT_SOURCES = (
    Path(__file__),
    REPO/'scripts/landscape_qualification/national/step9_crop_phase.py',
    REPO/'scripts/landscape_qualification/national/broadening_b_projection.py',
    REPO/'scripts/landscape_qualification/national/panorama_geometry.py',
    REPO/'scripts/landscape_qualification/national/graph_from_saved_measurements.py',
    REPO/'scripts/biel_visual_graph/teacher_local.py',
    REPO/'scripts/biel_visual_graph/teacher_worker.py',
    REPO/'scripts/cloud/biel/teacher_core.py',
)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def atomic_json(path: Path, obj: dict) -> None:
    base.atomic_json(path, obj)


def instrument_bindings() -> dict:
    out = {}
    for path in INSTRUMENT_SOURCES:
        if path.stat().st_size > 2 * 1024**2:
            raise ValueError(f'Named instrument source exceeds 2 MiB: {path}')
        out[str(path.resolve())] = sha_file(path)
    return out


def manifest_rows(path: Path) -> tuple[bytes, list[dict], list[dict]]:
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError('Eligibility manifest exceeds 2 MiB named-source limit')
    raw = path.read_bytes()
    obj = json.loads(raw)
    if obj.get('schema') != 'step9_repeat_measure_manifest/1' or not isinstance(obj.get('captures'), list):
        raise ValueError('Frozen eligibility manifest schema missing')
    accepted, rejected, seen = [], [], set()
    for row in obj['captures']:
        key = row.get('key')
        if not isinstance(key, str) or not key.startswith('google:') or key in seen:
            raise ValueError('Expected unique Google capture keys')
        seen.add(key)
        eligibility = row.get('eligibility', {})
        status = eligibility.get('status')
        if status not in ('accepted', 'rejected') or not isinstance(eligibility.get('reason'), str):
            raise ValueError(f'Eligibility status/reason missing: {key}')
        binding = row.get('metadata_record_binding')
        if not isinstance(binding, dict) or not is_sha(binding.get('sha256')):
            raise ValueError(f'Metadata-record binding missing: {key}')
        if status == 'rejected':
            rejected.append({'key': key, 'reason': eligibility['reason']})
            continue
        source = row.get('source_file', {})
        if (not isinstance(source.get('path'), str) or not Path(source['path']).is_absolute()
                or not isinstance(source.get('bytes'), int) or not 0 < source['bytes'] <= MAX_SOURCE_BYTES
                or not is_sha(source.get('sha256'))):
            raise ValueError(f'Source byte/hash binding invalid: {key}')
        wh = row.get('source_wh')
        if (not isinstance(wh, list) or len(wh) != 2 or not all(isinstance(v, int) for v in wh)
                or wh[0] != 2*wh[1] or wh[0] < 512):
            raise ValueError(f'Expected complete 2:1 panorama dimensions: {key}')
        widths = row.get('needed_widths')
        if (not isinstance(widths, list) or not widths or len(set(widths)) != len(widths)
                or any(w not in WIDTHS or w > wh[0] for w in widths)):
            raise ValueError(f'Width tier would upscale or is unsupported: {key}')
        accepted.append(row)
    if not accepted:
        raise ValueError('No accepted image-eligible captures')
    return raw, accepted, rejected


def unit_path(key: str, width: int, phase: int) -> Path:
    # Full digest makes filesystem identity independent of provider punctuation.
    return ROOT/'units'/sha_bytes(key.encode('utf-8'))/f'w{width}'/f'p{phase:03d}'


def capture_path(key: str, width: int) -> Path:
    return ROOT/'units'/sha_bytes(key.encode('utf-8'))/f'w{width}'


def units(rows: list[dict]):
    for row in rows:
        for width in row['needed_widths']:
            for phase in PHASES:
                yield row, width, phase


def check_resources(*, count_output: bool = False) -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if rss > MAX_RSS_KIB:
        raise RuntimeError('48 GiB job RSS physical guard exceeded')
    free = shutil.disk_usage(ROOT).free
    if free < MIN_DISK_FREE:
        raise RuntimeError('Evidence disk below 40 GiB free guard')
    available = None
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            available = int(line.split()[1])
            break
    if available is None or available < MIN_MEM_AVAILABLE_KIB:
        raise RuntimeError('Host below 24 GiB MemAvailable guard')
    size = None
    if count_output:
        size = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if size > OUTPUT_LIMIT:
            raise RuntimeError('64 GiB output physical guard exceeded')
    return {'peak_rss_kib': rss, 'disk_free_bytes': free,
            'host_mem_available_kib': available, 'output_bytes': size}


def plan(manifest: Path) -> None:
    raw, accepted, rejected = manifest_rows(manifest)
    binding = instrument_bindings()
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT/'plan.json'
    record = {'schema': 'step9_repeat_measure_plan/1', 'status': 'frozen',
              'manifest_path': str(manifest.resolve()), 'manifest_sha256': sha_bytes(raw),
              'instrument_sha256': sha_bytes(json.dumps(binding, sort_keys=True).encode()),
              'instrument_sources': binding, 'accepted_capture_count': len(accepted),
              'rejected_capture_count': len(rejected), 'rejected': rejected,
              'unit_count': sum(len(r['needed_widths'])*2 for r in accepted),
              'face_count': sum(len(r['needed_widths'])*8 for r in accepted),
              'phases': list(PHASES), 'four_view_yaws': list(base.FACE_YAWS),
              'face_side': base.SIDE, 'output_forecast_bytes': OUTPUT_FORECAST,
              'physical_guards': {'max_output_bytes': OUTPUT_LIMIT,
                                  'min_disk_free_bytes': MIN_DISK_FREE,
                                  'min_host_mem_available_kib': MIN_MEM_AVAILABLE_KIB,
                                  'max_job_rss_kib': MAX_RSS_KIB}}
    if target.exists():
        if json.loads(target.read_text()) != record:
            raise RuntimeError('Existing plan differs; do not replace frozen source or instrument')
        return
    atomic_json(target, record)


def bound_plan() -> tuple[dict, list[dict]]:
    path = ROOT/'plan.json'
    if not path.exists():
        raise RuntimeError('Frozen plan missing')
    plan_data = json.loads(path.read_text())
    manifest = Path(plan_data['manifest_path'])
    raw, accepted, rejected = manifest_rows(manifest)
    if (sha_bytes(raw) != plan_data['manifest_sha256']
            or instrument_bindings() != plan_data['instrument_sources']
            or len(accepted) != plan_data['accepted_capture_count']
            or len(rejected) != plan_data['rejected_capture_count']):
        raise RuntimeError('Frozen manifest/instrument changed')
    return plan_data, accepted


def prepare() -> None:
    started = time.monotonic()
    plan_data, accepted = bound_plan()
    plan_sha = sha_file(ROOT/'plan.json')
    check_resources()
    count = 0
    for row in accepted:
        source = row['source_file']
        path = Path(source['path'])
        if path.stat().st_size != source['bytes'] or sha_file(path) != source['sha256']:
            raise ValueError(f'Frozen source bytes changed: {row["key"]}')
        with Image.open(path) as image:
            rgb_native = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
        w0, h0 = row['source_wh']
        if rgb_native.shape != (h0, w0, 3):
            raise ValueError(f'Native image dimensions changed: {row["key"]}')
        for width in row['needed_widths']:
            if width == w0:
                rgb = rgb_native
            elif width == 512 and w0 > 1024:
                # Match the qualified two-stage source reduction exactly.
                intermediate = Image.fromarray(rgb_native).resize((1024,512),Image.Resampling.BOX)
                rgb = np.asarray(intermediate.resize((512,256),Image.Resampling.BOX),dtype=np.uint8)
            else:
                rgb = np.asarray(Image.fromarray(rgb_native).resize(
                    (width,width//2),Image.Resampling.BOX),dtype=np.uint8)
            rgb_sha = sha_bytes(rgb.tobytes())
            for phase in PHASES:
                dest = unit_path(row['key'], width, phase)
                receipt = dest/'input.json'
                if receipt.exists():
                    saved = json.loads(receipt.read_text())
                    if (saved.get('plan_sha256') != plan_sha or saved.get('capture_key') != row['key']
                            or saved.get('angular_source_rgb_sha256') != rgb_sha
                            or len(saved.get('faces', [])) != 4
                            or any(not Path(f['path']).exists() for f in saved['faces'])):
                        raise RuntimeError(f'Prepared checkpoint changed: {receipt}')
                    count += 1
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                faces = []
                for slot, yaw0 in enumerate(base.FACE_YAWS):
                    yaw = yaw0 + phase
                    pixels, support, _ = base.render(rgb, np.ones((width//2,width), bool),
                                                     base.SIDE, yaw)
                    if not support.all():
                        raise ValueError('Complete panorama rendered incomplete face support')
                    face_path = dest/f'f{slot}.png'
                    tmp = dest/f'f{slot}.tmp.png'
                    Image.fromarray(pixels).save(tmp)
                    os.replace(tmp, face_path)
                    faces.append({'slot': slot, 'yaw_deg': yaw, 'path': str(face_path),
                                  'rgb_sha256': sha_bytes(pixels.tobytes()),
                                  'support_pixels': int(support.sum()), 'source_width': width})
                atomic_json(receipt, {'schema': 'step9_repeat_measure_input/1',
                                      'plan_sha256': plan_sha, 'capture_key': row['key'],
                                      'source_path': str(path), 'source_sha256': source['sha256'],
                                      'angular_source_rgb_sha256': rgb_sha,
                                      'width_height': [width,width//2], 'phase_deg': phase,
                                      'faces': faces})
                count += 1
                if count % 32 == 0:
                    check_resources(count_output=True)
    if count != plan_data['unit_count']:
        raise ValueError('Prepared unit count differs from frozen plan')
    resources = check_resources(count_output=True)
    atomic_json(ROOT/'prepare_receipt.json', {
        'schema': 'step9_repeat_measure_prepare/1', 'status': 'complete',
        'plan_sha256': plan_sha, 'unit_count': count,
        'face_count': plan_data['face_count'], 'elapsed_seconds': time.monotonic()-started,
        'resources': resources})


def primary_moments(visual: dict, phase: int) -> dict[str, np.ndarray]:
    all_cells = np.ones(256, bool)
    all_patches = np.ones(4*1089, bool)
    regional = np.asarray(visual['regional_dense']).reshape(256,1024)
    values = {'primary_unmasked_geometry_dense': base.dense_moments(regional,all_cells,8,phase),
              'primary_unmasked_geometry_national_sparse': base.sparse_moments(
                  visual['national_ids'], visual['national_values'], all_cells, phase),
              'primary_support_indicator': base.dense_moments(
                  (np.asarray(visual['support33']).reshape(-1)>=.5).astype(np.float64)[:,None],
                  all_patches,33,phase)}
    for layer in (12,18):
        for form in ('raw','conditional'):
            key = f'cls_{form}_L{layer}'
            values[f'primary_unmasked_geometry_{key}'] = base.dense_moments(
                np.asarray(visual[key]).reshape(4*1089,1),all_patches,33,phase)
    return values


def save_npz(path: Path, values: dict) -> None:
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **values)
    os.replace(tmp,path)


def complete_capture(row: dict, width: int, plan_sha: str) -> None:
    target = capture_path(row['key'],width)
    receipt = target/'positioned_mean.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        artifact = target/'positioned_mean.npz'
        if (saved.get('plan_sha256') != plan_sha or saved.get('capture_key') != row['key']
                or not artifact.is_file() or sha_file(artifact) != saved.get('positioned_mean_sha256')):
            raise RuntimeError(f'Positioned checkpoint differs: {receipt}')
        return
    paths = [unit_path(row['key'],width,p)/'moments.npz' for p in PHASES]
    phase_receipts = [unit_path(row['key'],width,p)/'receipt.json' for p in PHASES]
    if not all(p.is_file() for p in paths+phase_receipts):
        return
    arrays = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            arrays.append({k:z[k] for k in z.files})
    if set(arrays[0]) != set(arrays[1]):
        raise ValueError('Phase moment family sets differ')
    mean = {k:(arrays[0][k]+arrays[1][k])*0.5 for k in arrays[0]}
    save_npz(target/'positioned_mean.npz',mean)
    atomic_json(receipt, {
        'schema':'step9_repeat_measure_positioned_mean/1','status':'complete',
        'plan_sha256':plan_sha,'capture_key':row['key'],'width':width,
        'phase_moment_paths':[str(p) for p in paths],
        'phase_moment_sha256':[sha_file(p) for p in paths],
        'moment_array_names':sorted(mean),
        'metric_interfaces':{
            'content':'real inner product of all m0 coefficients at vertical order 0',
            'vertical1':'real inner product of m0 coefficients at vertical order 1',
            'vertical2':'real inner product of m0 coefficients at vertical order 2',
            'K2':'absolute squared complex inner products for m1 and m2, summed over all vertical orders',
            'K3':'real(c1 squared times conjugate(c2)); all vertical orders'},
        'm0_controls':'all m0 coefficients at vertical orders 0,1,2',
        'positioned_mean_sha256':sha_file(target/'positioned_mean.npz')})


def run(card: int) -> None:
    started = time.monotonic()
    plan_data, accepted = bound_plan()
    plan_sha = sha_file(ROOT/'plan.json')
    prepared = json.loads((ROOT/'prepare_receipt.json').read_text())
    if prepared.get('status') != 'complete' or prepared.get('plan_sha256') != plan_sha:
        raise RuntimeError('Complete source-verified preparation required before GPU run')
    if card != 1:
        raise ValueError('This finite adapter is assigned to card 1')
    check_resources(count_output=True)
    teacher = REPO/'scripts/biel_visual_graph'
    sys.path.insert(0,str(teacher))
    import teacher_local as TL
    from teacher_worker import assets_root, write_result
    from graph_from_saved_measurements import graph_from_saved_measurements
    lock, admission = TL.admit(card)
    engine = None
    processed = 0
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = admission['uuid']
        import torch
        torch.set_num_threads(4)
        assets, asset_receipt, cache = assets_root()
        engine = TL.load_assets(assets,device='cuda:0',cpu_workers=4,
                                cache_root=cache,assets_receipt=asset_receipt,admission=admission)
        for row,width,phase in units(accepted):
            dest = unit_path(row['key'],width,phase)
            inp = json.loads((dest/'input.json').read_text())
            if inp['plan_sha256'] != plan_sha or inp['capture_key'] != row['key']:
                raise ValueError(f'Prepared input binding changed: {dest}')
            done = dest/'receipt.json'
            if done.exists():
                old = json.loads(done.read_text())
                if (old.get('status') != 'complete' or old.get('input_sha256') != sha_file(dest/'input.json')
                        or old.get('plan_sha256') != plan_sha
                        or any(not (dest/name).is_file() or sha_file(dest/name) != old.get(field)
                               for name,field in (('visual.npz','visual_sha256'),
                                                  ('moments.npz','moments_sha256'),
                                                  ('ring.json','ring_sha256')))
                        or any(not (dest/f'f{slot}'/'graph.json').is_file() for slot in range(4))):
                    raise RuntimeError(f'Measurement checkpoint differs: {done}')
                complete_capture(row,width,plan_sha)
                continue
            t0 = time.monotonic()
            chws, rows = base.load_four(inp)
            visual = base.visual_four(engine,chws)
            save_npz(dest/'visual.npz',visual)
            moments = primary_moments(visual,phase)
            save_npz(dest/'moments.npz',moments)
            torch.cuda.synchronize()
            full = engine.batch(chws,rows,check_hooks=False)
            if len(full) != 4:
                raise ValueError('Frozen teacher returned other than four faces')
            statuses, graph_statuses, graph_records = [], [], []
            for slot,result in enumerate(full):
                if (result['observation_id'] != rows[slot]['observation_id']
                        or result['pixel_sha256'] != rows[slot]['pixel_sha256']
                        or result['status'] not in ('measured','mask_excluded')):
                    raise ValueError('Teacher identity/status differs from bound face')
                for name in ('E','C','U','invalid'):
                    if not np.array_equal(result[name],visual[name][slot]):
                        raise ValueError(f'Visual/full teacher mask disagreement: {name}')
                face_dir = dest/f'f{slot}'
                write_result(face_dir,result,{'input_face':inp['faces'][slot],
                                              'card':admission,'plan_sha256':plan_sha})
                graph = (graph_from_saved_measurements(result,result) if result['status']=='measured'
                         else {'graph_status':'unavailable: saved teacher status mask_excluded',
                               'observation_id':result['observation_id']})
                atomic_json(face_dir/'graph.json',graph)
                statuses.append(result['status'])
                graph_statuses.append(graph['graph_status'])
                graph_records.append(graph)
            if all(s == 'measured' for s in statuses):
                faces = []
                for slot,g in enumerate(graph_records):
                    graph = g['graph']
                    relations = graph['part_relations']['items']
                    faces.append({'slot':slot,'counts':graph['counts'],
                                  'edge_count':len(graph['edges']['items']),
                                  'relations_total':len(relations),
                                  'relative_depth_observed':sum(r['relative_depth'] is not None for r in relations),
                                  'occlusion_observed':sum(r['occlusion'] is not None for r in relations)})
                ring = {'status':'complete_four_view_ring','faces':faces,
                        'cross_face_relations':'unmeasured',
                        'scope':'within-face support only; no stitched relations'}
            else:
                ring = {'status':'producer_limited_incomplete_ring','face_statuses':statuses,
                        'cross_face_relations':'unmeasured',
                        'scope':'within-face support only; no stitched relations'}
            atomic_json(dest/'ring.json',ring)
            atomic_json(done,{'schema':'step9_repeat_measure_capture_phase/1','status':'complete',
                              'plan_sha256':plan_sha,'input_sha256':sha_file(dest/'input.json'),
                              'capture_key':row['key'],'width':width,'phase_deg':phase,
                              'source_sha256':row['source_file']['sha256'],
                              'visual_sha256':sha_file(dest/'visual.npz'),
                              'moments_sha256':sha_file(dest/'moments.npz'),
                              'ring_sha256':sha_file(dest/'ring.json'),
                              'statuses':statuses,'graph_statuses':graph_statuses,
                              'ring_status':ring['status'],'visual_full_masks_equal':True,
                              'elapsed_seconds':time.monotonic()-t0,
                              'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated())})
            complete_capture(row,width,plan_sha)
            processed += 1
            if processed % 16 == 0:
                check_resources(count_output=True)
        resources = check_resources(count_output=True)
        atomic_json(ROOT/'run_receipt.json',{
            'schema':'step9_repeat_measure_run/1','status':'complete',
            'plan_sha256':plan_sha,'unit_count':plan_data['unit_count'],
            'face_count':plan_data['face_count'],'processed_this_invocation':processed,
            'card':admission,'elapsed_seconds':time.monotonic()-started,
            'resources':resources,'output_forecast_bytes':OUTPUT_FORECAST})
    finally:
        if engine is not None:
            engine.close()
        lock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('plan','prepare','run'))
    parser.add_argument('--manifest',type=Path,help='Frozen reviewed eligibility manifest (plan only)')
    parser.add_argument('--card',type=int,default=1)
    args = parser.parse_args()
    if args.operation == 'plan':
        if args.manifest is None:
            parser.error('plan requires --manifest')
        plan(args.manifest)
    elif args.operation == 'prepare':
        prepare()
    else:
        run(args.card)


if __name__ == '__main__':
    main()
