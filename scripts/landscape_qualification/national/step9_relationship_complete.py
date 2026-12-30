#!/usr/bin/env python3
"""Finite Step 9 relation completion on the already rendered four-face inputs.

prepare is metadata-only. GPU execution is explicit and stage-gated. The old
measurements remain authoritative and are never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CODEX = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ROOT = CODEX/'step9_relationship_completion_20261230'
INVENTORY = CODEX/'step9_relationship_support_20261230/inventory.json'
DEV = CODEX/'step9_crop_phase_20261230/run/sets'
AUG = CODEX/'step9_augmentation_20261230/run/sets'
REPEAT = CODEX/'step9_repeat_validation_20261230/measurement'
PROTOCOL = REPO/'v2/step9_relationship_completion_protocol_20261230.md'
SOURCES = (
    Path(__file__), HERE/'step9_crop_phase.py', HERE/'step9_repeat_measure.py',
    HERE/'graph_from_saved_measurements.py', HERE/'broadening_b_projection.py',
    HERE/'panorama_geometry.py', REPO/'scripts/cloud/biel/teacher_engine.py',
    REPO/'scripts/cloud/biel/teacher_core.py',
    REPO/'scripts/biel_visual_graph/teacher_local.py',
    REPO/'scripts/biel_visual_graph/teacher_worker.py', PROTOCOL,
)
MAX_NAMED_SOURCE = 2 * 1024**2
MAX_INVENTORY = 8 * 1024**2
MIN_DISK = 40 * 1024**3
MIN_AVAILABLE_KIB = 24 * 1024**2
MAX_RSS_KIB = 48 * 1024**2
OUTPUT_FORECAST = 5 * 1024**3
RTOL, ATOL = 1e-5, 1e-6


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')
    os.replace(tmp, path)


def read_json(path: Path, limit: int = MAX_NAMED_SOURCE):
    if path.stat().st_size > limit:
        raise ValueError(f'named JSON exceeds read limit: {path}')
    return json.loads(path.read_text())


def hex_bits(arr) -> str:
    return format(sum(int(v) << j for j, v in enumerate(np.asarray(arr, bool).ravel())), '016x')


def bool_bits(value: str):
    n = int(value, 16)
    return np.array([bool((n >> i) & 1) for i in range(64)], bool)


def source_bindings():
    out = {}
    for p in SOURCES:
        if not p.is_file() or p.stat().st_size > MAX_NAMED_SOURCE:
            raise ValueError(f'missing or oversized named source: {p}')
        out[str(p.resolve())] = {'bytes': p.stat().st_size, 'sha256': digest(p)}
    return out


def asset_bindings():
    sys.path.insert(0, str(REPO/'scripts/biel_visual_graph'))
    from teacher_worker import assets_root
    assets, receipt, cache = assets_root()
    out = {}
    for p in (assets/'assets.json', receipt):
        if not p.is_file() or p.stat().st_size > MAX_NAMED_SOURCE:
            raise ValueError(f'asset binding absent/oversized: {p}')
        out[str(p.resolve())] = {'bytes': p.stat().st_size, 'sha256': digest(p)}
    return {'root': str(assets.resolve()), 'receipt': str(receipt.resolve()),
            'cache': str(cache.resolve()), 'bindings': out}


def named_file(path: Path, *, limit: int = MAX_NAMED_SOURCE):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f'missing/oversized named file: {path}')
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size,
            'sha256': digest(path)}


def face_masks(face_dir: Path):
    meta = named_file(face_dir/'teacher.json')
    m = read_json(Path(meta['path']))
    npz = face_dir/'teacher.npz'
    if not npz.is_file() or npz.stat().st_size > 3*1024**2:
        raise ValueError(f'old face NPZ missing or oversized: {npz}')
    # np.load is lazy; only four 64-cell mask members are decompressed.
    with np.load(npz, allow_pickle=False) as z:
        masks = {k: np.asarray(z[k], bool) for k in ('E','C','U','invalid')}
    if any(a.shape != (64,) for a in masks.values()):
        raise ValueError(f'old mask shape changed: {npz}')
    if np.any(sum(a.astype(np.uint8) for a in masks.values()) != 1):
        raise ValueError(f'old mask families do not partition cells: {npz}')
    from teacher_core import support33
    support = support33(masks['E'])
    status = m.get('status')
    if status not in ('measured', 'mask_excluded'):
        raise ValueError(f'old status invalid: {face_dir}')
    if m.get('mask_origin') != 'new_national_dictionary_inference':
        raise ValueError(f'unsupported native-corpus mask origin: {face_dir}')
    eligible = int(masks['E'].sum()) >= 8 and int((support >= .5).sum()) >= 8
    return {'status': status, 'E_count': int(masks['E'].sum()),
            'U_count': int(masks['U'].sum()),
            'native_support_count': int((support >= .5).sum()),
            'eligible': bool(eligible and status == 'mask_excluded'),
            'mask_bits': {k: hex_bits(v) for k, v in masks.items()},
            'old_teacher_json': meta,
            'old_teacher_npz': {'path': str(npz.resolve()), 'bytes': npz.stat().st_size},
            'old_graph': {'path': str((face_dir/'graph.json').resolve()),
                          'bytes': (face_dir/'graph.json').stat().st_size}}


def unit_record(dataset, unit_id, old_path, input_path, capture, ci, width, phase, qi=None):
    old = Path(old_path)
    inp = named_file(Path(input_path))
    if len(capture.get('faces', [])) != 4 or capture.get('capture_key') is None:
        raise ValueError(f'four input faces required: {unit_id}')
    receipt_path = old/'receipt.json'
    receipt = named_file(receipt_path)
    old_receipt = read_json(receipt_path)
    if old_receipt.get('status') != 'complete' or old_receipt.get('input_sha256') != inp['sha256']:
        raise ValueError(f'old unit receipt binding changed: {unit_id}')
    old_statuses = old_receipt['statuses']
    faces = []
    for slot, face in enumerate(capture['faces']):
        if face['slot'] != slot or face['source_width'] != width:
            raise ValueError(f'face slot/width order changed: {unit_id}')
        png = Path(face['path'])
        if not png.is_file() or png.stat().st_size > 8*1024**2:
            raise ValueError(f'bound rendered PNG missing/oversized: {png}')
        oldf = face_masks(old/f'f{slot}')
        if oldf['status'] != old_statuses[slot]:
            raise ValueError(f'old face status disagrees with receipt: {unit_id}/{slot}')
        oldf['input_face'] = face
        oldf['png_bytes'] = png.stat().st_size
        faces.append(oldf)
    return {'dataset': dataset, 'unit_id': unit_id, 'old_unit_path': str(old.resolve()),
            'input_json': inp, 'old_receipt': receipt, 'capture': capture,
            'capture_key': capture['capture_key'], 'qi': qi, 'ci': ci,
            'width': width, 'phase_deg': phase, 'faces': faces,
            'pending_slots': [i for i, f in enumerate(faces) if f['eligible']],
            'old_statuses': old_statuses}


def prepare():
    start = time.monotonic()
    if INVENTORY.stat().st_size > MAX_INVENTORY:
        raise ValueError('repeat inventory exceeds named-source limit')
    inventory = read_json(INVENTORY, MAX_INVENTORY)
    if len(inventory['units']) != 828:
        raise ValueError('expected frozen 828 repeat units')
    sys.path.insert(0, str(REPO/'scripts/cloud/biel'))
    units = []
    for qi in range(12):
        for width in (512, 1024):
            for phase in (0, 22.5, 45, 67.5):
                sid = f'q{qi:02d}_w{width}_p{round(phase*10):03d}'
                directory = (AUG if phase == 67.5 else DEV)/sid
                inp_path = directory/'input.json'
                inp = read_json(inp_path)
                if inp['set_id'] != sid or inp['width_height'][0] != width or inp['phase_deg'] != phase:
                    raise ValueError(f'development input identity changed: {sid}')
                for ci, capture in enumerate(inp['captures']):
                    units.append(unit_record('development', f'{sid}_c{ci}', directory/f'c{ci}',
                                             inp_path, capture, ci, width, phase, qi))
    if len(units) != 384:
        raise ValueError('expected 384 development units')
    for old in inventory['units']:
        path = Path(old['unit_path'])
        inp_path = path/'input.json'
        inp = read_json(inp_path)
        width, phase = old['width'], old['phase_deg']
        if inp['capture_key'] != old['capture_key'] or inp['width_height'][0] != width or inp['phase_deg'] != phase:
            raise ValueError(f'repeat input/inventory disagree: {path}')
        uid = f'{path.parent.parent.name}_{path.parent.name}_{path.name}'
        rec = unit_record('repeat', uid, path, inp_path, inp, None, width, phase)
        if [f['status'] for f in rec['faces']] != [f['status'] for f in old['faces']]:
            raise ValueError(f'inventory face status changed: {path}')
        units.append(rec)
    # Prespecified lexicographic mixed units, retaining both angular widths.
    mixed = sorted((u for u in units if u['dataset'] == 'development' and
                    any(f['status'] == 'measured' for f in u['faces']) and
                    any(f['status'] == 'mask_excluded' for f in u['faces'])),
                   key=lambda u: u['unit_id'])
    parity = [mixed[0]['unit_id']]
    other_width = next(u['unit_id'] for u in mixed if u['width'] != mixed[0]['width'])
    parity.append(other_width)
    parity.append(next(u['unit_id'] for u in mixed if u['unit_id'] not in parity))
    src = source_bindings()
    assets = asset_bindings()
    plan = {'schema': 'step9_relationship_completion_plan/1', 'status': 'frozen',
            'source_bindings': src, 'asset_bindings': assets,
            'inventory': named_file(INVENTORY, limit=MAX_INVENTORY),
            'selection': 'old mask_excluded and E>=8 and support33(E)>=0.5 in >=8 native patches',
            'parity_unit_ids': parity, 'parity_tolerance': {'rtol': RTOL, 'atol': ATOL,
                'nan_equal': True, 'exact_fields': 'identities, statuses, masks, integer arrays'},
            'resource_guards': {'min_disk_free_bytes': MIN_DISK,
                'min_mem_available_kib': MIN_AVAILABLE_KIB, 'max_rss_kib': MAX_RSS_KIB},
            'output_forecast_bytes': OUTPUT_FORECAST, 'units': units}
    path = ROOT/'plan.json'
    if path.exists():
        if read_json(path, 25*1024**2) != plan:
            raise RuntimeError('frozen completion plan differs; never overwrite')
    else:
        atomic_json(path, plan)
    summary = summary_for(plan)
    summary['prepare_elapsed_seconds'] = time.monotonic()-start
    if (ROOT/'plan_summary.json').exists():
        previous = read_json(ROOT/'plan_summary.json')
        previous.pop('prepare_elapsed_seconds', None)
        summary_no_time = dict(summary); summary_no_time.pop('prepare_elapsed_seconds')
        if previous != summary_no_time:
            raise RuntimeError('frozen summary differs')
    else:
        atomic_json(ROOT/'plan_summary.json', summary)
    print(json.dumps(summary, sort_keys=True))


def summary_for(plan):
    result = {'schema': 'step9_relationship_completion_summary/1',
              'unit_count': len(plan['units']), 'parity_unit_ids': plan['parity_unit_ids'],
              'by_dataset': {}}
    for dataset in ('development', 'repeat'):
        units = [u for u in plan['units'] if u['dataset'] == dataset]
        faces = [f for u in units for f in u['faces']]
        capture_widths = {}
        for u in units:
            capture_widths.setdefault((u['capture_key'], u['width']), []).append(u)
        result['by_dataset'][dataset] = {
            'units': len(units), 'faces': len(faces),
            'measured_reused': sum(f['status'] == 'measured' for f in faces),
            'old_excluded': sum(f['status'] == 'mask_excluded' for f in faces),
            'pending_eligible': sum(f['eligible'] for f in faces),
            'pending_units': sum(bool(u['pending_slots']) for u in units),
            'ineligible_excluded': sum(f['status'] == 'mask_excluded' and not f['eligible'] for f in faces),
            'prospective_complete_four_units': sum(all(f['status']=='measured' or f['eligible']
                                                       for f in u['faces']) for u in units),
            'prospective_complete_eight_capture_widths': sum(
                len(group) >= 2 and all(all(f['status']=='measured' or f['eligible']
                                            for f in u['faces']) for u in group)
                for group in capture_widths.values()),
            'E_counts': {str(n): sum(f['E_count'] == n for f in faces) for n in range(65)},
            'U_counts': {str(n): sum(f['U_count'] == n for f in faces) for n in range(65)},
            'native_support_counts': {str(n): sum(f['native_support_count'] == n for f in faces)
                                      for n in sorted({f['native_support_count'] for f in faces})},
            'by_width_phase': {f'w{w}_p{int(round(p*10)):03d}': {
                'units': sum(u['width'] == w and u['phase_deg'] == p for u in units),
                'pending_faces': sum(len(u['pending_slots']) for u in units
                                     if u['width'] == w and u['phase_deg'] == p)}
                for w in sorted({u['width'] for u in units})
                for p in sorted({u['phase_deg'] for u in units})}}
    return result


def bound_plan():
    path = ROOT/'plan.json'
    if not path.is_file():
        raise RuntimeError('run prepare first')
    plan = read_json(path, 25*1024**2)
    if plan['source_bindings'] != source_bindings() or plan['asset_bindings'] != asset_bindings():
        raise RuntimeError('frozen source/asset binding changed')
    if plan['inventory'] != named_file(INVENTORY, limit=MAX_INVENTORY):
        raise RuntimeError('frozen inventory changed')
    for u in plan['units']:
        if u['input_json'] != named_file(Path(u['input_json']['path'])):
            raise RuntimeError(f'frozen input changed: {u["unit_id"]}')
        if u['old_receipt'] != named_file(Path(u['old_receipt']['path'])):
            raise RuntimeError(f'old unit receipt changed: {u["unit_id"]}')
        for f in u['faces']:
            p = Path(f['input_face']['path'])
            if not p.is_file() or p.stat().st_size != f['png_bytes']:
                raise RuntimeError(f'rendered face source changed: {p}')
            if f['old_teacher_json'] != named_file(Path(f['old_teacher_json']['path'])):
                raise RuntimeError(f'old teacher metadata changed: {u["unit_id"]}')
            npz = Path(f['old_teacher_npz']['path'])
            if not npz.is_file() or npz.stat().st_size != f['old_teacher_npz']['bytes']:
                raise RuntimeError(f'old teacher array size changed: {u["unit_id"]}')
    return plan


def resources():
    ROOT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(ROOT).free
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    available = next((int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()
                      if s.startswith('MemAvailable:')), 0)
    if free < MIN_DISK or available < MIN_AVAILABLE_KIB or rss > MAX_RSS_KIB:
        raise RuntimeError(f'physical guard: disk={free}, MemAvailableKiB={available}, RSSKiB={rss}')
    return {'disk_free_bytes': free, 'mem_available_kib': available, 'peak_rss_kib': rss}


def compare(a, b, label='root'):
    """Nested exact categorical/integer and tolerance-bound float comparison."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray) or a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'{label}: array shape/dtype differs')
        if a.dtype.kind == 'f':
            if not np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True):
                raise ValueError(f'{label}: float array differs')
        elif not np.array_equal(a, b):
            raise ValueError(f'{label}: integer/categorical array differs')
    elif isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError(f'{label}: object keys differ')
        for key in a:
            compare(a[key], b[key], f'{label}.{key}')
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            raise ValueError(f'{label}: list length differs')
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f'{label}[{i}]')
    elif isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        if a is None or b is None:
            if a != b: raise ValueError(f'{label}: null differs')
        elif not bool(np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)):
            raise ValueError(f'{label}: float differs')
    elif a != b:
        raise ValueError(f'{label}: value differs')


def verify_batch(full, rows, unit, *, policy):
    if len(full) != 4:
        raise ValueError('teacher returned other than four faces')
    for i, (res, row, old) in enumerate(zip(full, rows, unit['faces'])):
        if res['observation_id'] != row['observation_id'] or res['pixel_sha256'] != row['pixel_sha256']:
            raise ValueError(f'{unit["unit_id"]}/f{i}: identity differs')
        for key in ('E', 'C', 'U', 'invalid'):
            if not np.array_equal(res[key], bool_bits(old['mask_bits'][key])):
                raise ValueError(f'{unit["unit_id"]}/f{i}: {key} mask differs')
        # Production computes only formerly excluded, newly eligible slots.
        # An old measured face is deliberately mask_excluded in this fresh
        # batch; its archived measured result remains the reused evidence.
        expected = ('measured' if old['eligible'] else 'mask_excluded') if policy else old['status']
        if res['status'] != expected:
            raise ValueError(f'{unit["unit_id"]}/f{i}: status {res["status"]} differs from {expected}')
        if policy and old['eligible']:
            support = np.asarray(res['support33'])
            eligible_patch = support >= .5
            if int(eligible_patch.sum()) != old['native_support_count']:
                raise ValueError('native support count differs')
            lab = np.asarray(res['labels'])
            if lab.shape != (4, 1089) or np.any(lab[:, ~eligible_patch] != 255):
                raise ValueError('new labels escape E-supported native patches')


def policy_batch(engine, chws, rows, unit, *, all_four=False):
    import teacher_engine as TE
    original = TE.mask_from_codes
    called = [False]
    def wrapper(ids, values, roles, valid):
        masks = original(ids, values, roles, valid)
        if called[0] or len(masks['eligible']) != 4:
            raise ValueError('unexpected mask call or batch length')
        called[0] = True
        from teacher_core import support33
        support = support33(masks['E'])
        for i, old in enumerate(unit['faces']):
            for key in ('E', 'C', 'U', 'invalid'):
                if not np.array_equal(masks[key][i], bool_bits(old['mask_bits'][key])):
                    raise ValueError(f'{unit["unit_id"]}/f{i}: inferred {key} changed')
            candidate = masks['E'][i].sum() >= 8 and (support[i] >= .5).sum() >= 8
            masks['eligible'][i] = bool(candidate and (all_four or old['eligible']))
        return masks
    try:
        TE.mask_from_codes = wrapper
        full = engine.batch(chws, rows, check_hooks=False)
    finally:
        TE.mask_from_codes = original
    if not called[0]:
        raise ValueError('policy wrapper was not called')
    return full


def old_result(unit, slot):
    face = unit['faces'][slot]
    meta = read_json(Path(face['old_teacher_json']['path']))
    with np.load(face['old_teacher_npz']['path'], allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def json_scalar_form(value):
    """Use the archived producer's JSON representation, including layer keys."""
    return json.loads(json.dumps(value, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


def parity(engine, plan, plan_sha):
    sys.path.insert(0, str(HERE))
    import step9_crop_phase as base
    from graph_from_saved_measurements import graph_from_saved_measurements
    by_id = {u['unit_id']: u for u in plan['units']}
    evidence = []
    for uid in plan['parity_unit_ids']:
        u = by_id[uid]
        chws, rows = base.load_four(u['capture'])
        strict = engine.batch(chws, rows, check_hooks=False)
        verify_batch(strict, rows, u, policy=False)
        policy = policy_batch(engine, chws, rows, u, all_four=True)
        # Parity admits all four for the test. Every chosen mixed unit must have
        # E-supported native patches on each formerly excluded face.
        for i, old in enumerate(u['faces']):
            for key in ('E', 'C', 'U', 'invalid'):
                if not np.array_equal(policy[i][key], bool_bits(old['mask_bits'][key])):
                    raise ValueError(f'parity {uid}/f{i} mask differs')
            if old['status'] == 'measured':
                if policy[i]['status'] != 'measured':
                    raise ValueError(f'parity measured face lost: {uid}/f{i}')
                compare({k:v for k,v in strict[i].items() if isinstance(v,np.ndarray)},
                        {k:v for k,v in policy[i].items() if isinstance(v,np.ndarray)},
                        f'{uid}/f{i} strict-policy')
            meta, arr = old_result(u, i)
            if meta['status'] != strict[i]['status']:
                raise ValueError(f'parity old-strict status differs: {uid}/f{i}')
            live_meta = json_scalar_form({k:v for k,v in strict[i].items() if not isinstance(v,np.ndarray)})
            compare({k:meta[k] for k in live_meta}, live_meta,
                    f'{uid}/f{i} archive-strict metadata')
            compare(arr, {k:v for k,v in strict[i].items() if isinstance(v,np.ndarray)},
                    f'{uid}/f{i} archive-strict')
            if meta['status'] == 'measured':
                compare(live_meta, json_scalar_form({k:v for k,v in policy[i].items()
                                                     if not isinstance(v,np.ndarray)}),
                        f'{uid}/f{i} strict-policy metadata')
                old_graph = read_json(Path(u['old_unit_path'])/f'f{i}'/'graph.json', 2*1024**2)
                new_graph = json_scalar_form(graph_from_saved_measurements(strict[i], strict[i]))
                compare(old_graph, new_graph, f'{uid}/f{i} graph archive-strict')
                policy_graph = json_scalar_form(graph_from_saved_measurements(policy[i], policy[i]))
                compare(new_graph, policy_graph, f'{uid}/f{i} graph strict-policy')
        evidence.append({'unit_id': uid, 'width': u['width'],
                         'strict_statuses': [r['status'] for r in strict],
                         'policy_statuses': [r['status'] for r in policy]})
    receipt = {'schema':'step9_relationship_parity/1', 'status':'pass',
               'plan_sha256': plan_sha, 'units': evidence,
               'tolerance': {'rtol': RTOL, 'atol': ATOL, 'nan_equal': True}}
    path = ROOT/'measurement/parity_receipt.json'
    if path.exists():
        compare(read_json(path), receipt)
    else:
        atomic_json(path, receipt)


def output_dir(unit):
    return ROOT/'measurement'/unit['dataset']/unit['unit_id']


def complete_unit(engine, plan, unit, admission, plan_sha):
    sys.path.insert(0, str(HERE))
    import step9_crop_phase as base
    from teacher_worker import write_result
    from graph_from_saved_measurements import graph_from_saved_measurements
    dest = output_dir(unit)
    done = dest/'receipt.json'
    if done.exists():
        receipt = read_json(done)
        if (receipt.get('status') != 'complete' or receipt.get('plan_sha256') != plan_sha
                or receipt.get('unit_id') != unit['unit_id']):
            raise RuntimeError(f'completion checkpoint differs: {done}')
        for entry in receipt['new_faces']:
            for name, sha in entry['sha256'].items():
                if digest(dest/f'f{entry["slot"]}'/name) != sha:
                    raise RuntimeError(f'completed face artifact changed: {done}')
        return False
    if not unit['pending_slots']:
        return False
    chws, rows = base.load_four(unit['capture'])
    full = policy_batch(engine, chws, rows, unit)
    verify_batch(full, rows, unit, policy=True)
    # Write only newly admitted faces; existing measured evidence is referenced.
    new_faces = []
    for slot in unit['pending_slots']:
        face_dir = dest/f'f{slot}'
        if face_dir.exists():
            raise RuntimeError(f'unreceipted face artifact exists: {face_dir}')
        result = full[slot]
        graph = graph_from_saved_measurements(result, result)
        write_result(face_dir, result, {'input_face': unit['faces'][slot]['input_face'],
                                        'card': admission, 'completion_plan_sha256': plan_sha})
        atomic_json(face_dir/'graph.json', graph)
        new_faces.append({'slot': slot, 'graph_status': graph['graph_status'],
                          'sha256': {name: digest(face_dir/name)
                                     for name in ('teacher.npz','teacher.json','graph.json')}})
    old_reused = [{'slot':i, 'teacher_json':f['old_teacher_json']['path'],
                   'teacher_npz':f['old_teacher_npz']['path'], 'graph_json':f['old_graph']['path']}
                  for i,f in enumerate(unit['faces']) if f['status'] == 'measured']
    atomic_json(done, {'schema':'step9_relationship_completion_unit/1', 'status':'complete',
                       'plan_sha256': plan_sha, 'unit_id':unit['unit_id'],
                       'dataset':unit['dataset'], 'new_faces':new_faces,
                       'reused_measured_faces':old_reused,
                       'still_excluded_slots':[i for i,f in enumerate(unit['faces'])
                                               if f['status']=='mask_excluded' and not f['eligible']],
                       'resources':resources()})
    return True


def run(stage: str, card: int):
    plan = bound_plan()
    plan_sha = digest(ROOT/'plan.json')
    resources()
    if stage != 'parity':
        receipt = ROOT/'measurement/parity_receipt.json'
        if not receipt.exists() or read_json(receipt).get('status') != 'pass' or read_json(receipt)['plan_sha256'] != plan_sha:
            raise RuntimeError('prespecified three-unit parity must pass before completion')
    sys.path.insert(0, str(REPO/'scripts/biel_visual_graph'))
    import teacher_local as TL
    from teacher_worker import assets_root
    lock, admission = TL.admit(card)
    engine = None
    started = time.monotonic()
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = admission['uuid']
        import torch
        torch.set_num_threads(4)
        assets, receipt, cache = assets_root()
        engine = TL.load_assets(assets, device='cuda:0', cpu_workers=4,
                                cache_root=cache, assets_receipt=receipt, admission=admission)
        if stage == 'parity':
            parity(engine, plan, plan_sha)
            processed = 3
        else:
            processed = 0
            for unit in plan['units']:
                if unit['dataset'] != stage:
                    continue
                resources()
                if complete_unit(engine, plan, unit, admission, plan_sha):
                    processed += 1
                if processed and processed % 16 == 0:
                    atomic_json(ROOT/'measurement'/f'{stage}_progress.json',
                                {'schema':'step9_relationship_progress/1', 'plan_sha256':plan_sha,
                                 'processed_this_invocation':processed, 'last_unit_id':unit['unit_id'],
                                 'resources':resources()})
        atomic_json(ROOT/'measurement'/f'{stage}_run_receipt.json',
                    {'schema':'step9_relationship_run/1','stage':stage,'status':'complete',
                     'plan_sha256':plan_sha, 'processed_this_invocation':processed,
                     'elapsed_seconds':time.monotonic()-started,'card':admission,'resources':resources()})
    finally:
        if engine is not None:
            engine.close()
        lock.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('operation', choices=('prepare','run'))
    ap.add_argument('--stage', choices=('parity','development','repeat'))
    ap.add_argument('--card', type=int, default=1)
    args = ap.parse_args()
    if args.operation == 'prepare':
        prepare()
    else:
        if args.stage is None:
            ap.error('run requires --stage parity|development|repeat')
        run(args.stage, args.card)


if __name__ == '__main__':
    main()
