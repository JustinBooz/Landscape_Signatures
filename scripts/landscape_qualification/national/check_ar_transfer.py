#!/usr/bin/env python3
"""Independent, read-only oracle for the finite attention/relationship transfer.

Uses retained source pixels and producer artifacts, but never calls producer
moment, graph, kernel, or analysis helpers. No model or GPU is loaded.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231')
EXTRACT = ROOT / 'extractor'
OUT = ROOT / 'independent'
PHASES = {'A': (0.0, 45.0), 'B': (22.5, 67.5)}
BAND = math.atan(1 / math.sqrt(2))
RELATION_COLUMNS = (
    'angular_separation_rad', 'source_elevation_rad', 'target_elevation_rad',
    'cos_delta_azimuth', 'sin_delta_azimuth', 'attention',
    'attention_x_angular_separation', 'attention_x_source_elevation',
    'attention_x_target_elevation', 'attention_x_cos_delta_azimuth',
    'attention_x_sin_delta_azimuth', 'touch_fraction', 'attention_x_touch',
    'depth_order_x_sin_delta_azimuth', 'occlusion_order_x_sin_delta_azimuth',
)
PRIMARY_RELATIONS = tuple(c for c in RELATION_COLUMNS
                          if c not in ('sin_delta_azimuth', 'target_elevation_rad'))
PRIMARY_ENDPOINTS = ('attention_conditional_L12', 'attention_conditional_L18') + tuple(
    'relation_' + c for c in PRIMARY_RELATIONS)
COMPANIONS = ('attention_raw_L12', 'attention_raw_L18',
              'unitnorm_attention_conditional_L12', 'unitnorm_attention_conditional_L18')
ALL_ENDPOINTS = PRIMARY_ENDPOINTS + COMPANIONS
PAIRS = ('AA', 'AB', 'BA', 'BB')
SCHEMES = ('lv95_20km', 'lv95_10km', 'lv95_20km_shift10', 'lv95_40km')
ARMS = ('google_repeat', 'apple_repeat', 'cross_provider')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


@lru_cache(maxsize=4)
def area_and_ray(phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate each 33-grid cell's intersection with the fixed elevation band."""
    n = 33
    centers = 2 * (np.arange(n, dtype=np.float64) + .5) / n - 1
    u, v = np.meshgrid(centers, -centers)
    latitude = np.arctan2(v.ravel(), np.sqrt(1 + u.ravel() ** 2))
    longitude = np.arctan(u.ravel())
    nodes, weights = np.polynomial.legendre.leggauss(24)
    cell_area = np.empty(n * n, np.float64)
    t = math.tan(BAND)
    for row in range(n):
        for col in range(n):
            u0, u1 = -1 + 2 * col / n, -1 + 2 * (col + 1) / n
            v0, v1 = 1 - 2 * (row + 1) / n, 1 - 2 * row / n
            xs = (u0 + u1) / 2 + (u1 - u0) * nodes / 2
            cap = t * np.sqrt(1 + xs * xs)
            lo, hi = np.maximum(v0, -cap), np.minimum(v1, cap)
            def primitive(z):
                return z / ((1 + xs * xs) * np.sqrt(1 + xs * xs + z * z))
            cell_area[row * n + col] = (u1-u0) / 2 * np.dot(
                weights, np.where(hi > lo, primitive(hi) - primitive(lo), 0))
    theta = np.concatenate([longitude + math.radians(phase + 90 * face) for face in range(4)])
    return theta, np.tile(latitude, 4), np.tile(cell_area, 4)


def direct_attention_moments(patch: np.ndarray, phase: float) -> np.ndarray:
    patch = np.asarray(patch, np.float64).reshape(4 * 33 * 33)
    lon, lat, area = area_and_ray(phase)
    total = area.sum()
    out = np.zeros((1, 3, 3), np.complex128)
    z = np.sin(lat)
    az = np.cos(lat) * np.exp(-1j * lon)
    legendre = (np.ones_like(z), z, (3*z*z-1)/2)
    for ell in range(3):
        for m in range(3):
            out[0, ell, m] = np.dot(patch, area * legendre[ell] * az**m) / total
    return out


def k2(a: np.ndarray, b: np.ndarray) -> float:
    return float(sum(abs(np.vdot(a[:, :, m].ravel(), b[:, :, m].ravel()))**2 for m in (1, 2)))


def direct_face_relations(public: dict, yaw: float) -> dict:
    """Reconstruct the directed 15-column face readout from saved public parts."""
    values = {name: [] for name in RELATION_COLUMNS}
    categories = {name: {'unknown': 0} for name in ('depth', 'occlusion', 'touch')}
    if public['graph_status'] != 'measured_public_graph':
        return {'status': 'graph_unavailable', 'columns': {k: None for k in values},
                'denominators': {k: 0 for k in values}, 'categories': categories}
    graph = public['graph']
    check(graph['grid']['n'] == 33, 'relationship grid differs')
    parts = {p['id']: p for p in graph['parts'] if p.get('level') == 3}
    check(set(parts) <= {f'p3.{i}' for i in range(8)}, 'unknown deepest part')
    rays = {}
    a = math.radians(yaw)
    for name, part in parts.items():
        cells = part['cells']
        if not cells:
            continue
        check(all(isinstance(c, int) and 0 <= c < 1089 for c in cells), 'part cell invalid')
        x0 = sum(c % 33 + .5 for c in cells) / (33 * len(cells)) * 2 - 1
        z0 = 1 - sum(c // 33 + .5 for c in cells) / (33 * len(cells)) * 2
        denom = math.sqrt(1 + x0*x0 + z0*z0)
        xx = (math.cos(a) - x0*math.sin(a)) / denom
        yy = (math.sin(a) + x0*math.cos(a)) / denom
        zz = z0 / denom
        rays[name] = (math.atan2(yy, xx), math.atan2(zz, math.hypot(xx, yy)),
                      (xx, yy, zz))
    records = graph['part_relations']['items']
    check(len(records) == 28 and len({tuple(sorted((r['a'], r['b']))) for r in records}) == 28,
          'relationship universe differs')
    depth = {'a_nearer': 1, 'b_nearer': -1, 'indeterminate': 0}
    occlusion = {'a_occludes_b': 1, 'b_occludes_a': -1, 'none': 0, 'undetermined': 0}
    for rec in records:
        left, right = rec['a'], rec['b']
        if not rec['both_present'] or left not in rays or right not in rays:
            for family in categories.values():
                family['unknown'] += 2
            continue
        for family, token in [('depth', rec['relative_depth']),
                              ('occlusion', rec['occlusion']),
                              ('touch', str(rec['touch']).lower() if rec['touch'] is not None else None)]:
            label = token if token is not None else 'unknown'
            categories[family][label] = categories[family].get(label, 0) + 2
        for src, dst, orientation, att in ((left, right, 1, rec['attention_a_to_b']),
                                           (right, left, -1, rec['attention_b_to_a'])):
            az_s, el_s, v_s = rays[src]
            az_t, el_t, v_t = rays[dst]
            delta = math.atan2(math.sin(az_t-az_s), math.cos(az_t-az_s))
            sine, cosine = math.sin(delta), math.cos(delta)
            sep = math.acos(max(-1, min(1, sum(v_s[i]*v_t[i] for i in range(3)))))
            base = {'angular_separation_rad': sep, 'source_elevation_rad': el_s,
                    'target_elevation_rad': el_t, 'cos_delta_azimuth': cosine,
                    'sin_delta_azimuth': sine}
            for col, val in base.items():
                values[col].append(val)
            if att is not None and math.isfinite(float(att)):
                att = float(att)
                values['attention'].append(att)
                for col, val in base.items():
                    values['attention_x_' + col.removesuffix('_rad')].append(att*val)
                if rec['touch'] is not None:
                    values['attention_x_touch'].append(att*float(rec['touch']))
            if rec['touch'] is not None:
                values['touch_fraction'].append(float(rec['touch']))
            if rec['relative_depth'] is not None:
                check(rec['relative_depth'] in depth, 'unknown depth label')
                values['depth_order_x_sin_delta_azimuth'].append(
                    depth[rec['relative_depth']] * orientation * sine)
            if rec['occlusion'] is not None:
                check(rec['occlusion'] in occlusion, 'unknown occlusion label')
                values['occlusion_order_x_sin_delta_azimuth'].append(
                    occlusion[rec['occlusion']] * orientation * sine)
    return {'status': 'measured_public_graph',
            'columns': {k: sum(v)/len(v) if v else None for k,v in values.items()},
            'denominators': {k: len(v) for k,v in values.items()},
            'categories': categories, 'directed_possible': 56}


def relation_fixture() -> None:
    parts = [{'id': f'p3.{i}', 'level': 3, 'cells': [100 + 90*i]} for i in range(8)]
    pairs = [{'a': f'p3.{i}', 'b': f'p3.{j}', 'both_present': True,
              'relative_depth': 'indeterminate', 'occlusion': 'none',
              'touch': False, 'attention_a_to_b': 0.25,
              'attention_b_to_a': 0.25} for i,j in itertools.combinations(range(8),2)]
    public = {'graph_status': 'measured_public_graph',
              'graph': {'grid': {'n': 33}, 'parts': parts,
                        'part_relations': {'items': pairs}}}
    result = direct_face_relations(public, 22.5)
    check(all(result['denominators'][k] == 56 for k in RELATION_COLUMNS),
          'relation fixture directed counts differ')
    check(abs(result['columns']['sin_delta_azimuth']) < 1e-14,
          'relation fixture antisymmetric sine did not cancel')
    check(abs(result['columns']['source_elevation_rad'] -
              result['columns']['target_elevation_rad']) < 1e-14,
          'relation fixture source/target elevation did not match')
    check(result['columns']['depth_order_x_sin_delta_azimuth'] == 0 and
          result['columns']['occlusion_order_x_sin_delta_azimuth'] == 0,
          'relation fixture observed indeterminate order not neutral')


def direct_effect(objects: list[dict], endpoint: str) -> dict | None:
    """Quartet C/D from saved compact descriptors, independent of producer code."""
    if endpoint.startswith('relation_'):
        vals = [o['columns'][endpoint[9:]] for o in objects]
        if any(v is None or not math.isfinite(v) for v in vals):
            return None
        a,b,c,d = vals
        return {'C': (a-b)*(c-d), 'D': ((a-b)**2+(c-d)**2)/2,
                'same_place_cross_visit': ((a-c)**2+(b-d)**2)/2,
                'cross_visit_between_place': ((a-d)**2+(b-c)**2)/2,
                'energy_scale': max(v*v for v in vals)}
    unitnorm = endpoint.startswith('unitnorm_')
    name = endpoint.removeprefix('unitnorm_').removeprefix('attention_')
    arrays = [o['moments'][name] for o in objects]
    energy = [k2(v,v) for v in arrays]
    if unitnorm and min(energy) <= 0:
        return None
    def kern(i, j):
        val = k2(arrays[i], arrays[j])
        return val / math.sqrt(energy[i]*energy[j]) if unitnorm else val
    def squared(i, j):
        aa,bb,ab = kern(i,i),kern(j,j),kern(i,j)
        value = math.fsum((aa,bb,-2*ab))
        tol = 64 * np.finfo(float).eps * max(abs(aa),abs(bb))
        check(value >= -tol, f'negative attention squared distance: {value} < {-tol}')
        return max(value,0.0)
    return {'C': math.fsum((kern(0,2),-kern(0,3),-kern(1,2),kern(1,3))),
            'D': (squared(0,1)+squared(2,3))/2,
            'same_place_cross_visit': (squared(0,2)+squared(1,3))/2,
            'cross_visit_between_place': (squared(0,3)+squared(1,2))/2,
            'energy_scale': 1.0 if unitnorm else max(energy)}


def assert_numeric(actual, expected, where: str, *, rtol=4e-11, atol=3e-15) -> float:
    if actual is None or expected is None:
        check(actual is expected, f'missingness differs: {where}')
        return 0.0
    residual = abs(float(actual)-float(expected))
    check(residual <= atol + rtol*max(abs(actual),abs(expected)),
          f'numeric mismatch {where}: {actual} vs {expected}, residual={residual}')
    return residual


def _unit_path(key: str, layout: str, phase: float) -> Path:
    digest = hashlib.sha256(key.encode()).hexdigest()
    return EXTRACT / 'units' / digest / layout / f'p{int(round(10 * phase)):04d}'


def pilot() -> dict:
    start = time.monotonic()
    relation_fixture()
    plan_file = EXTRACT / 'plan.json'
    plan = json.loads(plan_file.read_bytes())
    registration = json.loads((ROOT / 'registration.json').read_bytes())
    pilot_keys = plan['pilot_capture_keys']
    check(len(pilot_keys) == 2, 'pilot must have exactly two captures')
    check(any('__apple__' in k for k in pilot_keys) and any('__google__' in k for k in pilot_keys),
          'pilot must contain one Apple and one Google capture')
    check(sha(Path(registration['protocol']['path'])) == registration['protocol']['sha256'],
          'registered protocol changed')
    plan_sha = sha(plan_file)
    run_file = EXTRACT / 'pilot_run_receipt.json'
    run = json.loads(run_file.read_bytes())
    check(run['status'] == 'complete' and run['plan_sha256'] == plan_sha, 'pilot receipt mismatch')
    report = {'schema': 'ar_transfer_independent_pilot/1', 'status': 'passed',
              'plan_sha256': plan_sha, 'pilot_run_receipt_sha256': sha(run_file),
              'captures': pilot_keys, 'units': 0, 'faces': 0, 'measured_graphs': 0,
              'mask_excluded_graphs': 0, 'max_moment_abs_error': 0.0,
              'min_decoded_source_hash_matches': 0, 'checked_files': {},
              'numeric_checks': [], 'notes': []}
    payload_bytes = 0
    ring_moments = {}
    face_relations = {}
    for key in pilot_keys:
        for layout, phases in PHASES.items():
            for phase in phases:
                dest = _unit_path(key, layout, phase)
                receipt_path = dest / 'receipt.json'
                receipt = json.loads(receipt_path.read_bytes())
                check(receipt['status'] == 'complete' and receipt['plan_sha256'] == plan_sha,
                      f'unit receipt mismatch: {dest}')
                inp_path = dest / 'input.json'
                inp = json.loads(inp_path.read_bytes())
                check(sha(inp_path) == receipt['input_sha256'], f'input hash mismatch: {dest}')
                check((inp['capture_key'], inp['layout'], inp['phase_deg']) == (key, layout, phase),
                      f'unit identity mismatch: {dest}')
                check(len(inp['faces']) == 4 and len(inp['teacher_rows']) == 4,
                      f'four-face input missing: {dest}')
                for i, face in enumerate(inp['faces']):
                    check(face['slot'] == i and face['yaw_deg'] == phase + 90 * i,
                          f'face order/angle mismatch: {dest}/{i}')
                    check(face['treatment'] == 'authentic' and face['synthetic'] is False and
                          face['full_support'] is True and face['full_supported_pixels'] == 518**2,
                          f'face provenance/support mismatch: {dest}/{i}')
                    source = Path(face['path'])
                    check(source.stat().st_size == face['png_bytes'] and sha(source) == face['sha256'],
                          f'PNG hash mismatch: {source}')
                    with Image.open(source) as im:
                        check(im.mode == 'RGB' and im.size == (518, 518), f'PNG geometry mismatch: {source}')
                        decoded = np.asarray(im, np.uint8)
                    check(hashlib.sha256(decoded.tobytes()).hexdigest() == face['rgb_sha256'],
                          f'decoded pixels mismatch: {source}')
                    report['min_decoded_source_hash_matches'] += 1
                    payload_bytes += source.stat().st_size
                    row = inp['teacher_rows'][i]
                    check(row['pixel_sha256'] == face['rgb_sha256'] and row['stored_hfov_deg'] == 90.0 and
                          row['stored_width'] == row['stored_height'] == 518 and
                          row['image_type'] == 'perspective_render' and row['reference_camera_json'] is None,
                          f'teacher camera/pixel binding mismatch: {dest}/{i}')
                visual_file, moment_file = dest/'visual.npz', dest/'moments.npz'
                check(sha(visual_file) == receipt['visual_sha256'] and
                      sha(moment_file) == receipt['moments_sha256'], f'array file hash mismatch: {dest}')
                report['checked_files'][str(visual_file)] = receipt['visual_sha256']
                report['checked_files'][str(moment_file)] = receipt['moments_sha256']
                payload_bytes += visual_file.stat().st_size + moment_file.stat().st_size
                visual_masks = {}
                with np.load(visual_file, allow_pickle=False) as visual, np.load(moment_file, allow_pickle=False) as moments:
                    check(set(visual.files) >= {'cls_raw_L12', 'cls_conditional_L12',
                          'cls_raw_L18', 'cls_conditional_L18', 'E', 'C', 'U', 'invalid', 'support33'},
                          f'visual fields incomplete: {dest}')
                    visual_masks = {name: visual[name].copy() for name in ('E','C','U','invalid','support33')}
                    for layer in (12, 18):
                        for form in ('raw', 'conditional'):
                            field = f'cls_{form}_L{layer}'
                            patch = visual[field]
                            check(patch.dtype == np.float32 and patch.shape == (4, 1089) and
                                  np.isfinite(patch).all() and np.all(patch >= 0),
                                  f'attention array invalid: {dest}/{field}')
                            if form == 'conditional':
                                check(np.allclose(patch.sum(axis=1), 1, atol=2e-6, rtol=0),
                                      f'conditional head-mean probability not normalized: {dest}/{field}')
                            expected = direct_attention_moments(patch, phase)
                            member = f'primary_unmasked_geometry_{field}'
                            observed = moments[member]
                            check(observed.shape == (1, 3, 3) and observed.dtype == np.complex128,
                                  f'moment shape/precision differs: {dest}/{member}')
                            residual = float(np.max(np.abs(expected - observed)))
                            report['max_moment_abs_error'] = max(report['max_moment_abs_error'], residual)
                            check(np.allclose(expected, observed, rtol=5e-11, atol=2e-14),
                                  f'direct moment mismatch {residual}: {dest}/{member}')
                            ring_moments[(key, layout, phase, field)] = observed.copy()
                report['units'] += 1
                for face, bound in zip(inp['faces'], receipt['faces']):
                    folder = dest / f'f{face["slot"]}'
                    for suffix, token in [('teacher.npz','teacher_sha256'),
                                          ('teacher.json','teacher_json_sha256'),
                                          ('graph.json','graph_sha256')]:
                        path = folder / suffix
                        check(sha(path) == bound[token], f'face artifact hash mismatch: {path}')
                        report['checked_files'][str(path)] = bound[token]
                        payload_bytes += path.stat().st_size
                    meta = json.loads((folder/'teacher.json').read_bytes())
                    graph = json.loads((folder/'graph.json').read_bytes())
                    check(meta['input_face'] == face and graph['graph_status'] == bound['graph_status'],
                          f'graph/source identity mismatch: {folder}')
                    with np.load(folder/'teacher.npz', allow_pickle=False) as teacher:
                        check(set(teacher.files) >= {'E','C','U','invalid','recomputed_mask_scores',
                              'mask_atom_ids','mask_atom_values'},
                              f'teacher mask provenance arrays missing: {folder}')
                        for mask_name in ('E','C','U','invalid'):
                            check(np.array_equal(teacher[mask_name], visual_masks[mask_name][face['slot']]),
                                  f'teacher/visual mask differs: {folder}/{mask_name}')
                        if meta['result']['status'] == 'measured':
                            check(set(teacher.files) >= {'labels','support33','pp','cell_depth',
                                  'cell_valid','cell_normals','node_tier','node_dist'},
                                  f'full measured teacher arrays missing: {folder}')
                            check(teacher['labels'].shape == (4,1089) and teacher['pp'].shape == (4,8,8),
                                  f'teacher part structure incomplete: {folder}')
                            check(np.array_equal(teacher['support33'], visual_masks['support33'][face['slot']]),
                                  f'teacher/visual support differs: {folder}')
                        else:
                            check(meta['result']['status'] == 'mask_excluded',
                                  f'unknown teacher status: {folder}')
                    if graph['graph_status'] == 'measured_public_graph':
                        check(graph['graph']['contract'] == 'bvg-graph-v1', f'graph contract differs: {folder}')
                        report['measured_graphs'] += 1
                    else:
                        check('unavailable' in graph['graph_status'], f'unknown graph status: {folder}')
                        report['mask_excluded_graphs'] += 1
                    face_relations[(key, layout, phase, face['slot'])] = direct_face_relations(
                        graph, face['yaw_deg'])
                    report['faces'] += 1
    check(report['units'] == 8 and report['faces'] == 32, 'two-capture pilot incomplete')
    for key in pilot_keys:
        for layout, phases in PHASES.items():
            for layer in (12,18):
                for form in ('raw','conditional'):
                    field = f'cls_{form}_L{layer}'
                    a, b = (ring_moments[(key, layout, p, field)] for p in phases)
                    mean = (a+b)/2
                    energy = k2(mean, mean)
                    check(np.isfinite(energy) and energy >= 0, 'K2 self energy invalid')
                    report['numeric_checks'].append({'capture_key': key, 'layout': layout,
                        'field': field, 'K2_self': energy})
    report['relationship_face_readouts'] = {
        f'{key}/{layout}/{phase:g}/{slot}': data
        for (key, layout, phase, slot), data in face_relations.items()}
    report['relationship_layout_readouts'] = {}
    for key in pilot_keys:
        for layout, phases in PHASES.items():
            faces = [face_relations[(key, layout, phase, slot)]
                     for phase in phases for slot in range(4)]
            cols = {}
            for name in RELATION_COLUMNS:
                vals = [f['columns'][name] for f in faces]
                cols[name] = sum(vals)/8 if all(v is not None for v in vals) else None
            report['relationship_layout_readouts'][f'{key}/{layout}'] = {
                'columns': cols,
                'face_support': {name: sum(f['columns'][name] is not None for f in faces)
                                 for name in RELATION_COLUMNS}}
    compact_file = ROOT / 'analysis/pilot/descriptors.json'
    check(compact_file.is_file(), 'pilot compact descriptors must exist before independent admission')
    compact = json.loads(compact_file.read_bytes())
    npz_file = Path(compact['moment_npz_path'])
    check(sha(npz_file) == compact['moment_npz_sha256'], 'pilot compact moments hash differs')
    report['compact_descriptor_sha256'] = sha(compact_file)
    report['compact_moment_npz_sha256'] = sha(npz_file)
    payload_bytes += compact_file.stat().st_size + npz_file.stat().st_size
    identities = [(r['capture_key'],r['layout']) for r in compact['identities']]
    check(len(identities) == 4 and set(identities) ==
          {(k, layout) for k in pilot_keys for layout in PHASES},
          'pilot descriptor identities differ')
    scalar_rows = {(r['capture_key'],r['layout']): r for r in compact['scalar_columns']}
    check(set(scalar_rows) == set(identities), 'pilot scalar descriptor identities differ')
    with np.load(npz_file, allow_pickle=False) as z:
        check(set(z.files) == {'conditional_L12','conditional_L18','raw_L12','raw_L18'},
              'pilot compact attention member set differs')
        for i,(key,layout) in enumerate(identities):
            phases = PHASES[layout]
            for layer in (12,18):
                for form in ('raw','conditional'):
                    name = f'{form}_L{layer}'
                    field = f'cls_{name}'
                    expected = (ring_moments[(key,layout,phases[0],field)] +
                                ring_moments[(key,layout,phases[1],field)]) / 2
                    observed = z[name][i]
                    residual = float(np.max(np.abs(expected-observed)))
                    check(residual <= 2e-14, f'compact layout moment mismatch: {key}/{layout}/{name}')
            direct = report['relationship_layout_readouts'][f'{key}/{layout}']
            saved = scalar_rows[(key,layout)]
            for col in RELATION_COLUMNS:
                assert_numeric(direct['columns'][col], saved['columns'][col],
                               f'compact relation {key}/{layout}/{col}', rtol=2e-11, atol=2e-14)
                check(direct['face_support'][col] == saved['support'][col]['known_faces'],
                      f'compact relation support mismatch: {key}/{layout}/{col}')
    saved_faces = {(r['capture_key'],r['layout'],float(r['phase_deg']),r['slot']): r
                   for r in compact['face_support']}
    check(set(saved_faces) == set(face_relations), 'pilot face support identities differ')
    for identity, direct in face_relations.items():
        saved = saved_faces[identity]
        for col in RELATION_COLUMNS:
            check(saved['denominators'][col] == direct['denominators'][col],
                  f'pilot face directed denominator mismatch: {identity}/{col}')
        for family in ('depth','occlusion','touch'):
            check(saved['categories'].get(family,{}).get('unknown',0) ==
                  direct['categories'][family].get('unknown',0),
                  f'pilot face unknown category mismatch: {identity}/{family}')
    report['compact_descriptor_crosscheck'] = 'all four capture-layouts, four attention arrays, 15 relation columns, strict-face support and face denominators/unknowns matched'
    report['payload_bytes_read_estimate'] = payload_bytes
    report['elapsed_seconds'] = time.monotonic()-start
    report['notes'].append('Independent attention moment quadrature, nonlinear K2 self-energy, all 15 graph scalar columns from retained part geometry, strict eight-face layout means, full source pixel and saved array binding; compared against compact analysis descriptors.')
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT/'pilot_review.json'
    target.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+'\n')
    return {'status': report['status'], 'units': report['units'], 'faces': report['faces'],
            'max_moment_abs_error': report['max_moment_abs_error'],
            'payload_bytes_read_estimate': payload_bytes, 'receipt': str(target)}


def compact_descriptors(path: Path) -> tuple[dict, dict, dict]:
    meta = json.loads(path.read_bytes())
    check(meta['schema'] == 'ar_transfer_compact_descriptors/1', 'compact descriptor schema differs')
    npz = Path(meta['moment_npz_path'])
    check(sha(npz) == meta['moment_npz_sha256'], 'compact attention file hash differs')
    ids = [(r['capture_key'],r['layout']) for r in meta['identities']]
    check(len(ids) == len(set(ids)) and len(ids) == len(meta['scalar_columns']),
          'compact descriptor identity mismatch')
    scalar = {(r['capture_key'],r['layout']): r for r in meta['scalar_columns']}
    check(set(scalar) == set(ids), 'compact scalar rows differ')
    desc = {}
    with np.load(npz, allow_pickle=False) as z:
        check(set(z.files) == {'conditional_L12','conditional_L18','raw_L12','raw_L18'},
              'compact moment member set differs')
        for name in z.files:
            check(z[name].shape == (len(ids),1,3,3) and z[name].dtype == np.complex128 and
                  np.isfinite(z[name]).all(), f'compact moment shape/dtype/finite differs: {name}')
        for i,key in enumerate(ids):
            desc[key] = {'moments': {name: z[name][i].copy() for name in z.files},
                         'columns': scalar[key]['columns'], 'support': scalar[key]['support']}
    return meta, desc, {'json': sha(path), 'npz': sha(npz),
                        'bytes': path.stat().st_size + npz.stat().st_size}


def fixed_quartet_rows(cohort: dict, desc: dict) -> tuple[dict, dict]:
    rows = {}
    missing = {}
    for q in cohort['quartets']:
        effects = {}
        for pair in PAIRS:
            ids = ((q['ep'],pair[0]),(q['eq'],pair[0]),
                   (q['lp'],pair[1]),(q['lq'],pair[1]))
            check(all(k in desc for k in ids), f'quartet descriptor missing: {q["quartet_id"]}/{pair}')
            objects = [desc[k] for k in ids]
            for endpoint in ALL_ENDPOINTS:
                effect = direct_effect(objects, endpoint)
                if effect is None:
                    missing[(q['arm'],pair,endpoint)] = missing.get((q['arm'],pair,endpoint),0) + 1
                    continue
                effects[pair,endpoint] = effect
                for stratum in q['strata']:
                    key = (stratum,q['quartet_id'],q['area_id'],q['arm'],pair,endpoint)
                    check(key not in rows, 'duplicate independent quartet row')
                    rows[key] = effect
        for endpoint in ALL_ENDPOINTS:
            if any((pair,endpoint) not in effects for pair in PAIRS):
                continue
            mean = {field: math.fsum(effects[pair,endpoint][field] for pair in PAIRS)/4
                    for field in ('C','D','same_place_cross_visit',
                                  'cross_visit_between_place','energy_scale')}
            for stratum in q['strata']:
                key = (stratum,q['quartet_id'],q['area_id'],q['arm'],
                       'layout_expectation',endpoint)
                rows[key] = mean
    return rows, missing


def fixed_area_rows(rows: dict) -> dict:
    grouped = {}
    for (stratum,qid,area,arm,pair,endpoint), effect in rows.items():
        grouped.setdefault((stratum,arm,pair,endpoint,area), []).append(effect)
    areas = {}
    for key, effects in grouped.items():
        count = len(effects)
        C = math.fsum(e['C'] for e in effects)/count
        D = math.fsum(e['D'] for e in effects)/count
        energy = math.fsum(e['energy_scale'] for e in effects)/count
        tol = 64 * np.finfo(float).eps * energy
        areas[key] = {'C':C,'D':D,'energy_scale':energy,
                      'D_resolution_tolerance':tol,
                      'score': C/D if D > tol else None,'quartets':count}
    return areas


def compare_effect_rows(independent: dict, saved: list[dict], *, area=False) -> tuple[int,float]:
    if area:
        fields = ('stratum','arm','layout_pair','endpoint','area_id')
    else:
        fields = ('stratum','quartet_id','area_id','arm','layout_pair','endpoint')
    actual = {}
    for row in saved:
        key = tuple(row[k] for k in fields)
        check(key not in actual, f'duplicate producer row: {key}')
        actual[key] = row
    check(set(independent) == set(actual),
          f'row membership differs: independent={len(independent)}, producer={len(actual)}, '
          f'only_independent={len(set(independent)-set(actual))}, '
          f'only_producer={len(set(actual)-set(independent))}')
    maximum = 0.0
    for key, effect in independent.items():
        row = actual[key]
        fields_numeric = ('C','D','energy_scale') if area else (
            'C','D','energy_scale','same_place_cross_visit','cross_visit_between_place')
        if area:
            fields_numeric += ('D_resolution_tolerance','score')
            check(effect['quartets'] == row['quartets'], f'area quartet count differs: {key}')
        for field in fields_numeric:
            maximum = max(maximum, assert_numeric(effect[field], row[field],
                                                   f'{key}/{field}', rtol=2e-10, atol=2e-16))
    return len(actual), maximum


def independent_simultaneous(areas: dict, area_meta: dict) -> dict:
    groups = {e: [] for e in PRIMARY_ENDPOINTS}
    for (stratum,arm,pair,endpoint,area), effect in areas.items():
        if stratum == 'primary' and arm == 'cross_provider' and pair == 'layout_expectation' \
                and endpoint in groups:
            groups[endpoint].append((area,effect))
    all_blocks = sorted({str(area_meta[area]['blocks']['lv95_20km'])
                         for rr in groups.values() for area,eff in rr
                         if eff['score'] is not None and math.isfinite(eff['score'])})
    G = len(all_blocks)
    check(G >= 10, 'fewer than ten shared primary geographic blocks')
    rng = np.random.default_rng(20261230 + ARMS.index('cross_provider')*100)
    ix = rng.integers(0,G,size=(10000,G))
    multiplicity = np.stack([(ix == j).sum(axis=1) for j in range(G)],axis=1)
    block_ix = {b:j for j,b in enumerate(all_blocks)}
    entries = {}
    scaled = []
    eligible = []
    for endpoint in PRIMARY_ENDPOINTS:
        rr = [(area,eff) for area,eff in groups[endpoint]
              if eff['score'] is not None and math.isfinite(eff['score'])]
        occupied = {str(area_meta[area]['blocks']['lv95_20km']) for area,_ in rr}
        entry = {'areas':len(rr),'blocks':len(occupied),
                 'quartets':sum(eff['quartets'] for _,eff in rr),
                 'zero_or_unresolved_D_areas':len(groups[endpoint])-len(rr),
                 'score':None if not rr else float(np.mean([eff['score'] for _,eff in rr]))}
        entries[endpoint] = entry
        if len(occupied) < 10:
            entry['status'] = 'unsupported_blocks'
            continue
        sums,counts = np.zeros(G),np.zeros(G,dtype=np.int64)
        for area,eff in rr:
            j = block_ix[str(area_meta[area]['blocks']['lv95_20km'])]
            sums[j] += eff['score']; counts[j] += 1
        numerator,denominator = multiplicity@sums,multiplicity@counts
        invalid = denominator <= 0
        if invalid.any():
            entry.update(status='degenerate_draws',degenerate_draws=int(invalid.sum()))
            continue
        boot = numerator/denominator
        sd = float(np.std(boot,ddof=1))
        entry['bootstrap_sd'] = sd
        if not math.isfinite(sd) or sd <= 0:
            entry['status'] = 'zero_or_invalid_se'
            continue
        scaled.append(np.abs((boot-entry['score'])/sd))
        eligible.append(endpoint)
    check(eligible, 'no simultaneous endpoint eligible')
    critical = float(np.quantile(np.max(np.stack(scaled),axis=0),.95))
    for endpoint in eligible:
        entry = entries[endpoint]
        half = critical*entry['bootstrap_sd']
        lo,hi = entry['score']-half,entry['score']+half
        entry.update(status='computed_approximate',simultaneous_interval_95=[lo,hi],
                     sign='positive' if lo>0 else 'negative' if hi<0 else 'not_detected')
    return {'global_blocks':G,'eligible_family':eligible,'critical_max_t_95':critical,
            'endpoints':entries}


def compare_simultaneous(independent: dict, saved: dict) -> dict:
    check(saved['status']=='computed_approximate' and saved['global_blocks']==independent['global_blocks'],
          'simultaneous shared blocks/status differ')
    check(saved['eligible_family']==independent['eligible_family'],
          'simultaneous eligible family differs')
    maximum = assert_numeric(independent['critical_max_t_95'],saved['critical_max_t_95'],
                             'critical max-t',rtol=1e-10,atol=1e-12)
    for endpoint in PRIMARY_ENDPOINTS:
        a,b = independent['endpoints'][endpoint],saved['endpoints'][endpoint]
        for field in ('areas','blocks','quartets','zero_or_unresolved_D_areas','status'):
            check(a[field]==b[field], f'simultaneous {endpoint}/{field} differs')
        for field in ('score','bootstrap_sd'):
            if field in a or field in b:
                maximum=max(maximum,assert_numeric(a.get(field),b.get(field),
                                                    f'simultaneous {endpoint}/{field}',
                                                    rtol=1e-10,atol=1e-12))
        if a['status']=='computed_approximate':
            check(a['sign']==b['sign'], f'simultaneous {endpoint}/sign differs')
            for i in (0,1):
                maximum=max(maximum,assert_numeric(a['simultaneous_interval_95'][i],
                    b['simultaneous_interval_95'][i],f'simultaneous {endpoint}/band{i}',
                    rtol=1e-10,atol=1e-12))
    return {'global_blocks':independent['global_blocks'],
            'eligible_endpoints':len(independent['eligible_family']),
            'critical_max_t_95':independent['critical_max_t_95'],
            'max_abs_residual':maximum}


def verify_content_subset(cohort: dict, result: dict) -> dict:
    """Re-select 80 from the exact old, named area rows before new readouts."""
    area_root = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
                     'step9_decisive_expansion_20261230/effects_v1/areas')
    names = sorted({q['area_id'] for q in cohort['quartets']})
    paths = [area_root / f'{name}.jsonl' for name in names]
    sizes = [p.stat().st_size for p in paths]
    check(sum(sizes) <= 64*1024**2, 'old content area source allowance exceeded')
    qids = {q['quartet_id'] for q in cohort['quartets'] if q['arm']=='cross_provider'}
    scores = {}
    old_bytes = 0
    for path in paths:
        expected = result['bindings'][str(path.resolve())]['sha256']
        check(sha(path)==expected, f'old content source hash differs: {path}')
        with path.open('rb') as f:
            for raw in f:
                old_bytes += len(raw)
                row=json.loads(raw)
                if (row.get('stratum'),row.get('arm'),row.get('treatment'),
                    row.get('variant'),row.get('field')) != \
                        ('primary','cross_provider','authentic','content','raw'):
                    continue
                qid=row['quartet_id']
                if qid not in qids:
                    continue
                pair=row['layout_pair']
                check(pair in PAIRS, 'unknown old content layout pairing')
                key=(qid,pair)
                check(key not in scores, 'duplicate old content comparison')
                scores[key]=float(row['same_visit_between_place_distance'])
    check(len(scores)==len(qids)*4, 'old content quartet/layout population differs')
    ranked=sorted((math.fsum(scores[q,p] for p in PAIRS)/4,q) for q in qids)
    roster=[q for _,q in ranked[:80]]
    check(roster==result['content_similar80']['quartet_ids'],
          'content-similar 80 roster differs')
    return {'source_files':len(paths),'source_bytes':old_bytes,'quartets':len(qids),
            'selected':len(roster),'boundary_D':[ranked[79][0],ranked[80][0]]}


def independent_pointwise(area_records: list[tuple[str,dict]], area_meta: dict,
                          scheme: str, seed: int) -> dict:
    valid=[(area,r) for area,r in area_records
           if r['score'] is not None and math.isfinite(r['score'])]
    byblock={}
    for area,r in valid:
        block=str(area_meta[area]['blocks'][scheme])
        byblock.setdefault(block,[]).append(r['score'])
    ids=sorted(byblock)
    result={'areas':len(valid),'blocks':len(ids),'quartets':sum(r['quartets'] for _,r in valid),
            'area_equal_C':None if not valid else float(np.mean([r['C'] for _,r in valid])),
            'area_equal_D':None if not valid else float(np.mean([r['D'] for _,r in valid])),
            'area_equal_score':None if not valid else float(np.mean([r['score'] for _,r in valid])),
            'positive_areas':sum(r['score']>0 for _,r in valid),
            'zero_or_unresolved_D_areas':len(area_records)-len(valid)}
    loo=[]
    for block in ids:
        remaining=[r['score'] for area,r in valid
                   if str(area_meta[area]['blocks'][scheme])!=block]
        if remaining:
            loo.append(float(np.mean(remaining)))
    result['leave_one_block_out_range']=[min(loo),max(loo)] if loo else None
    if len(ids)<10:
        result.update(status='too_few_blocks',pointwise_interval_95=None)
        return result
    rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(ids),size=(10000,len(ids)))
    totals=np.array([sum(byblock[b]) for b in ids])
    counts=np.array([len(byblock[b]) for b in ids])
    boot=totals[ix].sum(axis=1)/counts[ix].sum(axis=1)
    result.update(status='computed_approximate',replicates=10000,
                  pointwise_interval_95=[float(x) for x in np.quantile(boot,[.025,.975])],
                  bootstrap_sd=float(np.std(boot,ddof=1)))
    return result


def compare_pointwise(independent: dict, saved: dict, where: str,
                      *, bootstrap: bool) -> float:
    maximum=0.0
    for field in ('areas','blocks','quartets','positive_areas','zero_or_unresolved_D_areas','status'):
        check(independent[field]==saved[field],f'pointwise {where}/{field} differs')
    for field in ('area_equal_C','area_equal_D','area_equal_score'):
        maximum=max(maximum,assert_numeric(independent[field],saved[field],
                                           f'pointwise {where}/{field}',rtol=1e-10,atol=1e-12))
    a,b=independent['leave_one_block_out_range'],saved['leave_one_block_out_range']
    check((a is None)==(b is None),f'pointwise {where}/LOO missingness differs')
    if a is not None:
        for j in (0,1):
            maximum=max(maximum,assert_numeric(a[j],b[j],f'pointwise {where}/LOO{j}',
                                               rtol=1e-10,atol=1e-12))
    if bootstrap and independent['status']=='computed_approximate':
        check(independent['replicates']==saved['replicates']==10000,
              f'pointwise {where}/replicates differs')
        maximum=max(maximum,assert_numeric(independent['bootstrap_sd'],saved['bootstrap_sd'],
                                           f'pointwise {where}/sd',rtol=1e-10,atol=1e-12))
        for j in (0,1):
            maximum=max(maximum,assert_numeric(independent['pointwise_interval_95'][j],
                saved['pointwise_interval_95'][j],f'pointwise {where}/band{j}',
                rtol=1e-10,atol=1e-12))
    return maximum


def phase_squared(a: dict,b: dict,endpoint: str) -> float | None:
    if endpoint.startswith('relation_'):
        x,y=a['columns'][endpoint[9:]],b['columns'][endpoint[9:]]
        return None if x is None or y is None else (x-y)**2
    unitnorm=endpoint.startswith('unitnorm_')
    name=endpoint.removeprefix('unitnorm_').removeprefix('attention_')
    x,y=a['moments'][name],b['moments'][name]
    xx,yy,xy=k2(x,x),k2(y,y),k2(x,y)
    if unitnorm:
        if min(xx,yy)<=0:
            return None
        xx,yy,xy=1.0,1.0,xy/math.sqrt(xx*yy)
    value=math.fsum((xx,yy,-2*xy))
    tol=64*np.finfo(float).eps*max(abs(xx),abs(yy))
    check(value>=-tol,'negative phase squared displacement')
    return max(0.,value)


def compare_grid_sensitivity(cohort: dict,desc: dict,effects: dict,saved: dict) -> dict:
    phase={(key,endpoint):phase_squared(desc[key,'A'],desc[key,'B'],endpoint)
           for key in sorted({k for k,_ in desc}) for endpoint in ALL_ENDPOINTS}
    rows={}
    for q in cohort['quartets']:
        for endpoint in ALL_ENDPOINTS:
            values=[phase[q[field],endpoint] for field in ('ep','eq','lp','lq')]
            base=(q['quartet_id'],q['area_id'],q['arm'],endpoint)
            aa=effects.get(('primary',q['quartet_id'],q['area_id'],q['arm'],'AA',endpoint))
            bb=effects.get(('primary',q['quartet_id'],q['area_id'],q['arm'],'BB',endpoint))
            N=None if any(v is None for v in values) else math.fsum(values)/4
            D=None if aa is None or bb is None else (aa['D']+bb['D'])/2
            scale=None if aa is None or bb is None else (aa['energy_scale']+bb['energy_scale'])/2
            tol=None if scale is None else 64*np.finfo(float).eps*scale
            rows[base]={'same_capture_mean_squared':N,'same_layout_between_place_D':D,
                        'ratio':None if N is None or D is None or D<=tol else N/D}
    saved_rows={tuple(r[k] for k in ('quartet_id','area_id','arm','endpoint')):r
                for r in saved['per_quartet']}
    check(set(rows)==set(saved_rows),'grid sensitivity quartet membership differs')
    maximum=0.0
    for key,entry in rows.items():
        for field in ('same_capture_mean_squared','same_layout_between_place_D','ratio'):
            maximum=max(maximum,assert_numeric(entry[field],saved_rows[key][field],
                f'grid quartet {key}/{field}',rtol=1e-10,atol=2e-15))
    groups={}
    for (qid,area,arm,endpoint),entry in rows.items():
        groups.setdefault((arm,endpoint,area),[]).append(entry)
    per_area={}
    for key,entries in groups.items():
        valid=[r for r in entries if r['ratio'] is not None]
        n=None if not valid else float(np.mean([r['same_capture_mean_squared'] for r in valid]))
        d=None if not valid else float(np.mean([r['same_layout_between_place_D'] for r in valid]))
        per_area[key]={'quartets_available':len(valid),'quartets_total':len(entries),
                       'same_capture_mean_squared':n,'same_layout_between_place_D':d,
                       'ratio':None if not valid else n/d}
    saved_area={tuple(r[k] for k in ('arm','endpoint','area_id')):r
                for r in saved['per_area']}
    check(set(per_area)==set(saved_area),'grid sensitivity area membership differs')
    for key,entry in per_area.items():
        for field in ('quartets_available','quartets_total'):
            check(entry[field]==saved_area[key][field],f'grid area {key}/{field} differs')
        for field in ('same_capture_mean_squared','same_layout_between_place_D','ratio'):
            maximum=max(maximum,assert_numeric(entry[field],saved_area[key][field],
                f'grid area {key}/{field}',rtol=1e-10,atol=2e-15))
    totals={}
    for (arm,endpoint,area),entry in per_area.items():
        totals.setdefault((arm,endpoint),[]).append(entry)
    saved_totals={(r['arm'],r['endpoint']):r for r in saved['area_equal']}
    check(set(totals)==set(saved_totals),'grid area-equal membership differs')
    for key,entries in totals.items():
        valid=[r['ratio'] for r in entries if r['ratio'] is not None]
        row=saved_totals[key]
        check(row['areas_available']==len(valid) and row['areas_total']==len(entries),
              f'grid area-equal support differs: {key}')
        score=None if not valid else float(np.mean(valid))
        maximum=max(maximum,assert_numeric(score,row['area_equal_ratio'],
            f'grid area-equal {key}/ratio',rtol=1e-10,atol=2e-15))
        limits=None if not valid else (min(valid),max(valid))
        check((limits is None)==(row['ratio_range'] is None),
              f'grid area-equal {key}/range missingness differs')
        if limits is not None:
            for j in (0,1):
                maximum=max(maximum,assert_numeric(limits[j],row['ratio_range'][j],
                    f'grid area-equal {key}/range{j}',rtol=1e-10,atol=2e-15))
    return {'phase_distances':len(phase),'quartet_rows':len(rows),'area_rows':len(per_area),
            'area_equal_rows':len(totals),'max_abs_residual':maximum}


def final_replay() -> dict:
    start=time.monotonic()
    result_file=ROOT/'analysis/results.json'
    descriptor_file=ROOT/'analysis/descriptors.json'
    cohort_file=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
                     'step9_decisive_expansion_20261230/cohort_v1/analysis.json')
    for p in (result_file,descriptor_file,cohort_file):
        check(p.stat().st_size<=512*1024**2,f'final replay input exceeds admitted size: {p}')
    result=json.loads(result_file.read_bytes())
    cohort=json.loads(cohort_file.read_bytes())
    compact,desc,descriptor_cost=compact_descriptors(descriptor_file)
    check(result['schema']=='ar_transfer_analysis/1' and len(desc)==708,
          'final schema/descriptor population differs')
    check(sha(cohort_file)==result['bindings'][str(cohort_file.resolve())]['sha256'],
          'final cohort source binding differs')
    check(len(cohort['quartets'])==191 and len({k for k,_ in desc})==354,
          'final cohort/descriptor capture population differs')
    old=verify_content_subset(cohort,result)
    effects,missing=fixed_quartet_rows(cohort,desc)
    missing_saved={(r['arm'],r['layout_pair'],r['endpoint']):r['missing_quartets']
                   for r in result['missing_quartets']}
    check(missing==missing_saved,'missing quartet counts differ')
    area_meta={r['area_id']:r for r in cohort['areas']}
    report={'schema':'ar_transfer_independent_final/1','status':'passed',
            'result_sha256':sha(result_file),'compact_descriptor_hashes':descriptor_cost,
            'cohort_sha256':sha(cohort_file),'content_selection':old,
            'quartet_rows':{},'area_rows':{},'simultaneous':{},
            'pointwise_checked':0,'phase_rows_checked':0,'max_abs_residual':0.0}
    for label in ('all','content_similar80'):
        subset=None if label=='all' else set(result['content_similar80']['quartet_ids'])
        rr={k:v for k,v in effects.items() if subset is None or k[1] in subset}
        ar=fixed_area_rows(rr)
        actual=result['analyses'][label]
        n,e=compare_effect_rows(rr,actual['quartet_rows'])
        report['quartet_rows'][label]=n
        report['max_abs_residual']=max(report['max_abs_residual'],e)
        n,e=compare_effect_rows(ar,actual['area_rows'],area=True)
        report['area_rows'][label]=n
        report['max_abs_residual']=max(report['max_abs_residual'],e)
        sim=independent_simultaneous(ar,area_meta)
        report['simultaneous'][label]=compare_simultaneous(sim,actual['primary_simultaneous'])
        report['max_abs_residual']=max(report['max_abs_residual'],
                                       report['simultaneous'][label]['max_abs_residual'])
        for summary in actual['summaries']:
            key=(summary['stratum'],summary['arm'],summary['layout_pair'],summary['endpoint'])
            source=[(area,eff) for (s,arm,pair,ep,area),eff in ar.items()
                    if (s,arm,pair,ep)==key]
            check(len(source)==len(summary['per_area']),f'summary area count differs: {label}/{key}')
            selected=(summary['endpoint'] in PRIMARY_ENDPOINTS and
                      summary['arm']=='cross_provider' and
                      (summary['layout_pair']=='layout_expectation' or
                       summary['stratum']=='primary'))
            for si,saved_geo in enumerate(summary['geographic_uncertainty']):
                scheme=SCHEMES[si]
                check(saved_geo['scheme']==scheme,f'geographic scheme order differs: {label}/{key}')
                seed=20261230+ARMS.index(summary['arm'])*100+si
                independent=independent_pointwise(source,area_meta,scheme,seed) if selected else \
                    independent_pointwise_no_bootstrap(source,area_meta,scheme)
                residual=compare_pointwise(independent,saved_geo,
                    f'{label}/{key}/{scheme}',bootstrap=selected)
                report['max_abs_residual']=max(report['max_abs_residual'],residual)
                if selected: report['pointwise_checked']+=1
    grid=compare_grid_sensitivity(cohort,desc,effects,result['same_capture_physical_layout'])
    report['physical_grid']=grid
    report['max_abs_residual']=max(report['max_abs_residual'],grid['max_abs_residual'])
    report['phase_rows_checked']=grid['phase_distances']
    report['elapsed_seconds']=time.monotonic()-start
    report['input_bytes_read_estimate']=(result_file.stat().st_size+cohort_file.stat().st_size+
                                         descriptor_cost['bytes']+2*old['source_bytes'])
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'final_review.json'
    target.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
    return {'status':'passed','receipt':str(target),'max_abs_residual':report['max_abs_residual'],
            'pointwise_checked':report['pointwise_checked'],'elapsed_seconds':report['elapsed_seconds']}


def independent_pointwise_no_bootstrap(area_records: list[tuple[str,dict]],
                                       area_meta: dict,scheme: str) -> dict:
    """Compute population/status/LOO only for secondary, unselected intervals."""
    valid=[(area,r) for area,r in area_records
           if r['score'] is not None and math.isfinite(r['score'])]
    ids=sorted({str(area_meta[area]['blocks'][scheme]) for area,_ in valid})
    out={'areas':len(valid),'blocks':len(ids),'quartets':sum(r['quartets'] for _,r in valid),
         'area_equal_C':None if not valid else float(np.mean([r['C'] for _,r in valid])),
         'area_equal_D':None if not valid else float(np.mean([r['D'] for _,r in valid])),
         'area_equal_score':None if not valid else float(np.mean([r['score'] for _,r in valid])),
         'positive_areas':sum(r['score']>0 for _,r in valid),
         'zero_or_unresolved_D_areas':len(area_records)-len(valid),
         'status':'computed_approximate' if len(ids)>=10 else 'too_few_blocks'}
    loo=[]
    for block in ids:
        remaining=[r['score'] for area,r in valid if str(area_meta[area]['blocks'][scheme])!=block]
        if remaining:loo.append(float(np.mean(remaining)))
    out['leave_one_block_out_range']=[min(loo),max(loo)] if loo else None
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('pilot','final'))
    args = parser.parse_args()
    print(json.dumps(pilot() if args.action=='pilot' else final_replay(), sort_keys=True))
