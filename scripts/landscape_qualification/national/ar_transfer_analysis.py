#!/usr/bin/env python3
"""Fixed, source-bound attention/relationship transfer readout for Step 9.

The extractor supplies authentic saved teacher outputs. This module performs no
image or model inference and never selects endpoints from their outcomes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

import step9_crop_phase_relations as relation

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231')
PROTOCOL = Path(__file__).resolve().parents[3] / 'v2/ar_transfer_protocol_20261231.md'
COHORT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_decisive_expansion_20261230/cohort_v1/analysis.json')
OLD_AREAS = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_decisive_expansion_20261230/effects_v1/areas')
LAYOUTS = ('A', 'B')
PAIRS = ('AA', 'AB', 'BA', 'BB')
ARMS = ('google_repeat', 'apple_repeat', 'cross_provider')
PRIMARY_RELATIONS = tuple(c for c in relation.COLUMNS if c not in ('sin_delta_azimuth', 'target_elevation_rad'))
ATTENTION = ('conditional_L12', 'conditional_L18')
RAW_ATTENTION = ('raw_L12', 'raw_L18')
PRIMARY_ENDPOINTS = tuple('attention_' + x for x in ATTENTION) + tuple('relation_' + x for x in PRIMARY_RELATIONS)
ALL_ENDPOINTS = PRIMARY_ENDPOINTS + tuple('attention_' + x for x in RAW_ATTENTION) + tuple('unitnorm_attention_' + x for x in ATTENTION)
SCHEMES = ('lv95_20km', 'lv95_10km', 'lv95_20km_shift10', 'lv95_40km')
STRATA = ('primary', 'offset5', 'repeat_season', 'crossgap180', 'common3', 'no_severe_source_pixelation')
MAX_JSON = 64 * 1024**2
MAX_GRAPH = 2 * 1024**2
MAX_NPZ = 64 * 1024**2
MAX_OUTPUT = 256 * 1024**2  # finite cap for duplicated fixed-stratum audit rows


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def read_bound(path: Path, bindings: dict, limit: int = MAX_JSON, expected: str | None = None) -> bytes:
    size = path.stat().st_size
    if size > limit:
        raise ValueError(f'Named input exceeds read limit: {path} ({size})')
    raw = path.read_bytes()
    if len(raw) != size:
        raise ValueError(f'Input changed size during read: {path}')
    h = digest(raw)
    if expected is not None and h != expected:
        raise ValueError(f'Input hash differs: {path}')
    bindings[str(path.resolve())] = {'bytes': size, 'sha256': h}
    return raw


def save_new(path: Path, obj) -> None:
    raw = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if len(raw) > MAX_OUTPUT:
        raise ValueError('Analysis JSON output exceeds 256 MiB')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f'Existing checkpoint differs: {path}')
        return
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(raw)
    tmp.replace(path)


def kernel(a: np.ndarray, b: np.ndarray) -> float:
    """The qualified angular K2 kernel, including all ell rows for m=1,2."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (3, 3):
        raise ValueError('Attention moment shapes differ')
    c1 = np.vdot(a[:, :, 1].ravel(), b[:, :, 1].ravel())
    c2 = np.vdot(a[:, :, 2].ravel(), b[:, :, 2].ravel())
    return float(abs(c1)**2 + abs(c2)**2)


def safe_distance(aa: float, bb: float, ab: float) -> float:
    value = math.fsum((aa, bb, -2 * ab))
    scale = max(abs(aa), abs(bb))
    if value < 0:
        if scale <= 0 or -value > 64 * np.finfo(float).eps * scale:
            raise ArithmeticError('Negative squared distance beyond relative kernel rounding')
        return 0.0
    return value


def kernel_effect(vals: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], unitnorm=False):
    a, b, c, d = vals  # early place p/q, later place p/q
    objects = (a, b, c, d)
    selfk = [kernel(x, x) for x in objects]
    if unitnorm and any(x <= 0 for x in selfk):
        return None
    def k(i, j):
        v = kernel(objects[i], objects[j])
        return v / math.sqrt(selfk[i] * selfk[j]) if unitnorm else v
    C = math.fsum((k(0, 2), -k(0, 3), -k(1, 2), k(1, 3)))
    D = .5 * (safe_distance(k(0, 0), k(1, 1), k(0, 1)) +
              safe_distance(k(2, 2), k(3, 3), k(2, 3)))
    same = .5 * (safe_distance(k(0, 0), k(2, 2), k(0, 2)) +
                 safe_distance(k(1, 1), k(3, 3), k(1, 3)))
    cross = .5 * (safe_distance(k(0, 0), k(3, 3), k(0, 3)) +
                  safe_distance(k(1, 1), k(2, 2), k(1, 2)))
    return {'C': C, 'D': D, 'same_place_cross_visit': same,
            'cross_visit_between_place': cross,
            'energy_scale': 1. if unitnorm else max(selfk)}


def scalar_effect(values: tuple[float | None, ...]):
    if any(v is None or not math.isfinite(v) for v in values):
        return None
    a, b, c, d = values
    C = (a - b) * (c - d)
    D = .5 * ((a - b)**2 + (c - d)**2)
    same = .5 * ((a - c)**2 + (b - d)**2)
    cross = .5 * ((a - d)**2 + (b - c)**2)
    return {'C': C, 'D': D, 'same_place_cross_visit': same,
            'cross_visit_between_place': cross,
            'energy_scale': max(v*v for v in values)}


def score_mean(rows: list[dict]) -> dict:
    if not rows:
        return {'C': None, 'D': None, 'score': None, 'quartets': 0}
    C = math.fsum(r['C'] for r in rows) / len(rows)
    D = math.fsum(r['D'] for r in rows) / len(rows)
    energy = math.fsum(r['energy_scale'] for r in rows) / len(rows)
    tolerance = 64 * np.finfo(float).eps * energy
    return {'C': C, 'D': D, 'energy_scale': energy,
            'D_resolution_tolerance': tolerance,
            'score': C / D if D > tolerance else None, 'quartets': len(rows)}


def aggregate_quartets(rows: list[dict]):
    """Require four layout pairings for each quartet expectation."""
    out = list(rows)
    grouped = defaultdict(dict)
    for r in rows:
        key = (r['stratum'], r['quartet_id'], r['area_id'], r['arm'], r['endpoint'])
        if r['layout_pair'] in grouped[key]:
            raise ValueError('Duplicate quartet/layout/endpoint')
        grouped[key][r['layout_pair']] = r
    for (stratum, qid, area, arm, endpoint), pairs in grouped.items():
        if set(pairs) != set(PAIRS):
            continue
        effect = {field: math.fsum(pairs[p][field] for p in PAIRS) / 4
                  for field in ('C', 'D', 'same_place_cross_visit', 'cross_visit_between_place',
                                'energy_scale')}
        out.append({'stratum': stratum, 'quartet_id': qid, 'area_id': area,
                    'arm': arm, 'endpoint': endpoint, 'layout_pair': 'layout_expectation', **effect})
    return out


def area_rows(rows: list[dict]):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['stratum'], r['arm'], r['layout_pair'], r['endpoint'], r['area_id'])].append(r)
    out = []
    for (stratum, arm, layout, endpoint, area), group in sorted(groups.items()):
        means = score_mean(group)
        out.append({'stratum': stratum, 'arm': arm, 'layout_pair': layout,
                    'endpoint': endpoint, 'area_id': area, **means})
    return out


def block_summary(area: list[dict], area_meta: dict, scheme: str, *, seed: int,
                  draws: int = 10000, minimum_blocks: int = 10):
    """Equal-area scores; resample whole geographic blocks with shared draws."""
    valid = [r for r in area if r['score'] is not None and math.isfinite(r['score'])]
    groups = defaultdict(list)
    for r in valid:
        groups[str(area_meta[r['area_id']]['blocks'][scheme])].append(float(r['score']))
    ids = sorted(groups)
    scores = np.array([r['score'] for r in valid], dtype=np.float64)
    output = {'scheme': scheme, 'areas': len(valid), 'blocks': len(ids),
              'quartets': sum(r['quartets'] for r in valid),
              'area_equal_C': None if not valid else float(np.mean([r['C'] for r in valid])),
              'area_equal_D': None if not valid else float(np.mean([r['D'] for r in valid])),
              'area_equal_score': None if not valid else float(scores.mean()),
              'positive_areas': int((scores > 0).sum()),
              'zero_or_unresolved_D_areas': len(area) - len(valid),
              'label': 'Selected geographic block uncertainty; not a national probability-sample interval'}
    loo = []
    for block in ids:
        drop = set(r['area_id'] for r in valid if str(area_meta[r['area_id']]['blocks'][scheme]) == block)
        left = [r['score'] for r in valid if r['area_id'] not in drop]
        if left:
            loo.append(float(np.mean(left)))
    output['leave_one_block_out_range'] = [min(loo), max(loo)] if loo else None
    if len(ids) < minimum_blocks:
        output.update(status='too_few_blocks', pointwise_interval_95=None)
        return output, None
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(ids), size=(draws, len(ids)))
    sums = np.array([sum(groups[k]) for k in ids])
    counts = np.array([len(groups[k]) for k in ids])
    boot = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
    output.update(status='computed_approximate', replicates=draws,
                  pointwise_interval_95=[float(x) for x in np.quantile(boot, [.025, .975])],
                  bootstrap_sd=float(np.std(boot, ddof=1)))
    return output, boot


def simultaneous_bands(area: list[dict], area_meta: dict, scheme: str, *, seed: int,
                       draws: int = 10000, minimum_blocks: int = 10):
    """Shared global block draws and max-t across fixed 15 primary endpoints."""
    byendpoint = defaultdict(list)
    for r in area:
        if r['endpoint'] in PRIMARY_ENDPOINTS:
            byendpoint[r['endpoint']].append(r)
    for endpoint in PRIMARY_ENDPOINTS:
        byendpoint.setdefault(endpoint, [])
    all_blocks = sorted({str(area_meta[r['area_id']]['blocks'][scheme])
                         for rr in byendpoint.values() for r in rr if r['score'] is not None})
    G = len(all_blocks)
    result = {'scheme': scheme, 'endpoint_count': len(PRIMARY_ENDPOINTS),
              'global_blocks': G, 'draws': draws, 'seed': seed,
              'method': 'shared geographic-block bootstrap max absolute centered t; selected blocks only',
              'endpoints': {}}
    if G < minimum_blocks:
        for endpoint in PRIMARY_ENDPOINTS:
            rr = [r for r in byendpoint[endpoint] if r['score'] is not None and math.isfinite(r['score'])]
            occupied = {str(area_meta[r['area_id']]['blocks'][scheme]) for r in rr}
            result['endpoints'][endpoint] = {
                'areas': len(rr), 'blocks': len(occupied),
                'quartets': sum(r['quartets'] for r in rr),
                'zero_or_unresolved_D_areas': len(byendpoint[endpoint]) - len(rr),
                'score': None if not rr else float(np.mean([r['score'] for r in rr])),
                'status': 'unsupported_blocks'}
        result['status'] = 'too_few_global_blocks'
        return result
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, G, size=(draws, G))
    draw_counts = np.stack([(ix == b).sum(axis=1) for b in range(G)], axis=1)
    byblock = {b: i for i, b in enumerate(all_blocks)}
    deviations = []
    eligible = []
    for endpoint in PRIMARY_ENDPOINTS:
        rr = [r for r in byendpoint[endpoint] if r['score'] is not None and math.isfinite(r['score'])]
        occupied = {str(area_meta[r['area_id']]['blocks'][scheme]) for r in rr}
        entry = {'areas': len(rr), 'blocks': len(occupied), 'quartets': sum(r['quartets'] for r in rr),
                 'zero_or_unresolved_D_areas': len(byendpoint[endpoint]) - len(rr),
                 'score': None if not rr else float(np.mean([r['score'] for r in rr]))}
        result['endpoints'][endpoint] = entry
        if len(occupied) < minimum_blocks:
            entry['status'] = 'unsupported_blocks'
            continue
        sums = np.zeros(G); counts = np.zeros(G, dtype=np.int64)
        for r in rr:
            i = byblock[str(area_meta[r['area_id']]['blocks'][scheme])]
            sums[i] += r['score']; counts[i] += 1
        numerator = draw_counts @ sums
        denominator = draw_counts @ counts
        valid = denominator > 0
        if not valid.all():
            entry.update(status='degenerate_draws', degenerate_draws=int((~valid).sum()))
            continue
        boot = numerator / denominator
        sd = float(np.std(boot, ddof=1))
        entry['bootstrap_sd'] = sd
        if not math.isfinite(sd) or sd <= 0:
            entry['status'] = 'zero_or_invalid_se'
            continue
        deviations.append(np.abs((boot - entry['score']) / sd))
        eligible.append(endpoint)
    result['eligible_family'] = eligible
    if not eligible:
        result['status'] = 'no_eligible_endpoints'
        return result
    critical = float(np.quantile(np.max(np.stack(deviations), axis=0), .95))
    result.update(status='computed_approximate', critical_max_t_95=critical)
    for endpoint in eligible:
        entry = result['endpoints'][endpoint]
        half = critical * entry['bootstrap_sd']
        lo, hi = entry['score'] - half, entry['score'] + half
        entry.update(status='computed_approximate', simultaneous_interval_95=[lo, hi],
                     sign='positive' if lo > 0 else 'negative' if hi < 0 else 'not_detected')
    return result


def old_content_subset(cohort: dict, bindings: dict):
    """Freeze 80 low-content-D quartets from accepted old authentic rows."""
    qids = {q['quartet_id'] for q in cohort['quartets'] if q['arm'] == 'cross_provider'}
    areas = sorted({q['area_id'] for q in cohort['quartets']})
    paths = [OLD_AREAS / f'{area}.jsonl' for area in areas]
    sizes = [p.stat().st_size for p in paths]
    if sum(sizes) > 64 * 1024**2:
        raise ValueError('Old named area rows exceed admitted 64 MiB source allowance')
    rows = defaultdict(dict)
    for path in paths:
        raw = read_bound(path, bindings, limit=64 * 1024**2)
        for line in raw.splitlines():
            r = json.loads(line)
            if (r.get('stratum'), r.get('arm'), r.get('treatment'), r.get('variant'), r.get('field')) != \
                    ('primary', 'cross_provider', 'authentic', 'content', 'raw'):
                continue
            qid = r['quartet_id']
            if qid in qids:
                pair = r['layout_pair']
                if pair in rows[qid]:
                    raise ValueError('Duplicate old content D layout')
                rows[qid][pair] = float(r['same_visit_between_place_distance'])
    if set(rows) != qids or any(set(pairs) != set(PAIRS) for pairs in rows.values()):
        raise ValueError('Old content D roster does not match frozen quartets/layouts')
    ranked = sorted((math.fsum(rows[q][p] for p in PAIRS) / 4, q) for q in qids)
    chosen = [qid for _, qid in ranked[:len(ranked)//2]]
    return {'quartet_ids': chosen, 'count': len(chosen), 'boundary_D': [ranked[79][0], ranked[80][0]],
            'boundary_tied': ranked[79][0] == ranked[80][0], 'ranking': 'ascending (mean four-layout old native content D,quartet_id)'}, set(chosen)


def verify_frozen_roster(path: Path, subset_info: dict, execution_bindings: dict) -> str:
    """Reuse the pre-outcome roster despite later execution-only bindings."""
    raw = path.read_bytes()
    frozen = json.loads(raw)
    if frozen.get('schema') != 'ar_transfer_content_roster/1' or frozen.get('subset') != subset_info:
        raise ValueError('Pre-outcome content roster differs from fixed old-content calculation')
    source = frozen.get('source_bindings')
    if not isinstance(source, dict) or not source:
        raise ValueError('Pre-outcome content roster has no source bindings')
    for name, expected in source.items():
        if execution_bindings.get(name) != expected:
            raise ValueError(f'Pre-outcome roster source differs: {name}')
    return digest(raw)


def with_absent_part_placeholders(public: dict) -> dict:
    """Adapt sparse public graph parts to the old fixed eight-slot readout.

    The graph builder omits absent part nodes but retains the full 28-pair
    relation universe. Empty placeholders have no rays and add no observation.
    """
    if public.get('graph_status') != 'measured_public_graph':
        return public
    graph = public['graph']
    parts = [p for p in graph['parts'] if p.get('level') == 3]
    found = {p['id'] for p in parts}
    expected = {f'p3.{i}' for i in range(8)}
    if len(parts) != len(found) or not found <= expected:
        raise ValueError('Unexpected or duplicated deepest part identity')
    if found == expected:
        return public
    copy = dict(public)
    copy['graph'] = dict(graph)
    copy['graph']['parts'] = list(graph['parts']) + [
        {'id': missing, 'level': 3, 'cells': []} for missing in sorted(expected - found)]
    return copy


def summarize(rows: list[dict], cohort: dict, subset: set[str]):
    areas = {r['area_id']: r for r in cohort['areas']}
    allrows = aggregate_quartets(rows)
    outputs = {}
    for label, selected in (('all', None), ('content_similar80', subset)):
        chosen = [r for r in allrows if selected is None or r['quartet_id'] in selected]
        expected_areas = defaultdict(set)
        expected_quartets = defaultdict(set)
        for q in cohort['quartets']:
            if selected is not None and q['quartet_id'] not in selected:
                continue
            for stratum in q['strata']:
                expected_areas[stratum, q['arm']].add(q['area_id'])
                expected_quartets[stratum, q['arm']].add(q['quartet_id'])
        arows = area_rows(chosen)
        summaries = []
        grouped = defaultdict(list)
        for r in arows:
            grouped[(r['stratum'], r['arm'], r['layout_pair'], r['endpoint'])].append(r)
        for (stratum, arm, layout, endpoint), rr in sorted(grouped.items()):
            summary = {'stratum': stratum, 'arm': arm, 'layout_pair': layout, 'endpoint': endpoint,
                       'per_area': rr, 'geographic_uncertainty': [],
                       'expected_areas': len(expected_areas[stratum, arm]),
                       'expected_quartets': len(expected_quartets[stratum, arm]),
                       'missing_area_ids': sorted(expected_areas[stratum, arm] -
                                                  {r['area_id'] for r in rr})}
            for si, scheme in enumerate(SCHEMES):
                seed = 20261230 + ARMS.index(arm) * 100 + si
                x, _ = block_summary(rr, areas, scheme, seed=seed)
                summary['geographic_uncertainty'].append(x)
            summaries.append(summary)
        primary = [r for r in arows if r['stratum'] == 'primary' and r['arm'] == 'cross_provider'
                   and r['layout_pair'] == 'layout_expectation']
        sim = simultaneous_bands(primary, areas, SCHEMES[0], seed=20261230 + ARMS.index('cross_provider')*100)
        outputs[label] = {'quartet_rows': chosen, 'area_rows': arows, 'summaries': summaries,
                          'primary_simultaneous': sim}
    return outputs


def load_descriptors(index: dict, bindings: dict):
    """Read only named saved phase moments and public graphs, no model outputs."""
    units = index['units']
    groups = defaultdict(dict)
    face_support = []
    bytes_read = 0
    for unit in units:
        key, layout, phase = unit['capture_key'], unit['layout'], float(unit['phase_deg'])
        if layout not in LAYOUTS or phase not in ({'A': (0., 45.), 'B': (22.5, 67.5)}[layout]):
            raise ValueError('Unexpected capture/layout/phase')
        rec = json.loads(read_bound(Path(unit['receipt_path']), bindings, 100_000))
        if rec.get('status') != 'complete' or rec.get('capture_key') != key:
            raise ValueError('Unit receipt incomplete or identity differs')
        moment_path = Path(unit['moments_path'])
        raw = read_bound(moment_path, bindings, MAX_NPZ, rec['moments_sha256'])
        bytes_read += len(raw)
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            moments = {x: np.asarray(z[f'primary_unmasked_geometry_cls_{x}']).copy()
                       for x in (*ATTENTION, *RAW_ATTENTION)}
        for x, arr in moments.items():
            if not np.iscomplexobj(arr) or not np.isfinite(arr).all():
                raise ValueError(f'Invalid attention moments: {x}')
        faces = unit['faces']
        if len(faces) != 4 or {f['slot'] for f in faces} != set(range(4)):
            raise ValueError('Incomplete four-face unit')
        values = defaultdict(list)
        denoms = defaultdict(int)
        for f in faces:
            path = Path(f['graph_path'])
            expected = next((x['graph_sha256'] for x in rec.get('faces', []) if x['slot'] == f['slot']), None)
            raw = read_bound(path, bindings, MAX_GRAPH, expected)
            bytes_read += len(raw)
            graph = json.loads(raw)
            readout = relation.face_readout(with_absent_part_placeholders(graph), float(f['yaw_deg']))
            if readout['status'] != 'measured_public_graph':
                readout = {'status': readout['status'],
                           'columns': {c: None for c in relation.COLUMNS},
                           'denominators': {c: 0 for c in relation.COLUMNS},
                           'categories': readout.get('categories', {})}
            for col in relation.COLUMNS:
                v = readout['columns'][col]
                values[col].append(v)
                denoms[col] += readout['denominators'][col]
            face_support.append({'capture_key': key, 'layout': layout, 'phase_deg': phase,
                                 'slot': f['slot'], 'status': readout['status'],
                                 'directed_possible': 56,
                                 'denominators': readout['denominators'],
                                 'categories': readout['categories']})
        columns = {c: float(np.mean(values[c])) if len(values[c]) == 4 and all(v is not None for v in values[c])
                   else None for c in relation.COLUMNS}
        ident = (key, layout)
        if phase in groups[ident]:
            raise ValueError('Duplicate four-view phase')
        groups[ident][phase] = {'moments': moments, 'columns': columns,
                                'denominators': dict(denoms),
                                'known_faces': {c: sum(v is not None for v in values[c]) for c in relation.COLUMNS}}
    desc = {}
    for (key, layout), phases in groups.items():
        expected = {'A': (0., 45.), 'B': (22.5, 67.5)}[layout]
        if set(phases) != set(expected):
            raise ValueError('Eight-view layout phases incomplete')
        aa, bb = (phases[p] for p in expected)
        moments = {x: .5 * (aa['moments'][x] + bb['moments'][x]) for x in (*ATTENTION, *RAW_ATTENTION)}
        cols = {c: .5 * (aa['columns'][c] + bb['columns'][c])
                if aa['columns'][c] is not None and bb['columns'][c] is not None else None
                for c in relation.COLUMNS}
        desc[key, layout] = {'moments': moments, 'columns': cols,
                             'support': {c: {'known_faces': aa['known_faces'][c] + bb['known_faces'][c],
                                             'required_faces': 8,
                                             'directed_observations': aa['denominators'][c] + bb['denominators'][c]}
                                         for c in relation.COLUMNS}}
    return desc, face_support, bytes_read


def save_descriptors(out: Path, desc: dict, face_support: list[dict], bindings: dict):
    """Small independent-replay surface, with exact complex moments retained."""
    ids = sorted(desc)
    arrays = {name: np.stack([desc[k]['moments'][name] for k in ids])
              for name in (*ATTENTION, *RAW_ATTENTION)}
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / 'descriptors.npz'
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as z:
            if set(z.files) != set(arrays) or any(not np.array_equal(z[name], arr) for name, arr in arrays.items()):
                raise FileExistsError('Existing compact attention descriptors differ')
    else:
        tmp = npz_path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(npz_path)
    meta = {'schema': 'ar_transfer_compact_descriptors/1',
            'identities': [{'capture_key': k, 'layout': l} for k, l in ids],
            'moment_npz_path': str(npz_path), 'moment_npz_sha256': digest(npz_path.read_bytes()),
            'moment_shapes': {k: list(v.shape) for k, v in arrays.items()},
            'scalar_columns': [{'capture_key': k, 'layout': l,
                                'columns': desc[k, l]['columns'],
                                'support': desc[k, l]['support']} for k, l in ids],
            'face_support': face_support, 'source_bindings': bindings}
    save_new(out / 'descriptors.json', meta)


def quartet_rows(cohort: dict, desc: dict):
    rows = []; missing = defaultdict(int)
    for q in cohort['quartets']:
        for pair in PAIRS:
            early, late = pair
            keys = [(q['ep'], early), (q['eq'], early), (q['lp'], late), (q['lq'], late)]
            if any(k not in desc for k in keys):
                raise ValueError('Frozen quartet capture/layout descriptor missing')
            objects = [desc[k] for k in keys]
            for endpoint in ALL_ENDPOINTS:
                if endpoint.startswith('relation_'):
                    effect = scalar_effect(tuple(o['columns'][endpoint[9:]] for o in objects))
                else:
                    unitnorm = endpoint.startswith('unitnorm_')
                    name = endpoint.removeprefix('unitnorm_').removeprefix('attention_')
                    effect = kernel_effect(tuple(o['moments'][name] for o in objects), unitnorm=unitnorm)
                if effect is None:
                    missing[(q['arm'], pair, endpoint)] += 1
                    continue
                for stratum in q['strata']:
                    rows.append({'stratum': stratum, 'quartet_id': q['quartet_id'],
                                 'area_id': q['area_id'], 'arm': q['arm'],
                                 'layout_pair': pair, 'endpoint': endpoint, **effect})
    return rows, [{'arm': a, 'layout_pair': p, 'endpoint': e, 'missing_quartets': n}
                  for (a, p, e), n in sorted(missing.items())]


def phase_grid_sensitivity(cohort: dict, phase: list[dict], rows: list[dict]):
    """Same-capture A/B displacement against AA/BB within-visit D."""
    shifts = {(r['capture_key'], r['endpoint']): r['phase_distance_squared'] for r in phase}
    byrow = {(r['quartet_id'], r['layout_pair'], r['endpoint']): r for r in rows
             if r['stratum'] == 'primary'}
    out = []
    for q in cohort['quartets']:
        keys = [q[k] for k in ('ep', 'eq', 'lp', 'lq')]
        for endpoint in ALL_ENDPOINTS:
            vals = [shifts.get((key, endpoint)) for key in keys]
            aa = byrow.get((q['quartet_id'], 'AA', endpoint))
            bb = byrow.get((q['quartet_id'], 'BB', endpoint))
            n = None if any(v is None for v in vals) else math.fsum(vals)/4
            d = None if aa is None or bb is None else .5*(aa['D']+bb['D'])
            scale = None if aa is None or bb is None else .5*(aa['energy_scale']+bb['energy_scale'])
            tol = None if scale is None else 64*np.finfo(float).eps*scale
            out.append({'quartet_id': q['quartet_id'], 'area_id': q['area_id'],
                        'arm': q['arm'], 'endpoint': endpoint,
                        'same_capture_mean_squared': n,
                        'same_layout_between_place_D': d,
                        'ratio': None if n is None or d is None or d <= tol else n/d})
    grouped = defaultdict(list)
    for r in out:
        grouped[(r['arm'], r['endpoint'], r['area_id'])].append(r)
    per_area = []
    for (arm, endpoint, area), rr in sorted(grouped.items()):
        valid = [r for r in rr if r['ratio'] is not None]
        if valid:
            n = float(np.mean([r['same_capture_mean_squared'] for r in valid]))
            d = float(np.mean([r['same_layout_between_place_D'] for r in valid]))
            ratio = n/d
        else:
            n = d = ratio = None
        per_area.append({'arm': arm, 'endpoint': endpoint, 'area_id': area,
                         'quartets_available': len(valid), 'quartets_total': len(rr),
                         'same_capture_mean_squared': n,
                         'same_layout_between_place_D': d, 'ratio': ratio})
    grand = []
    groups = defaultdict(list)
    for r in per_area:
        groups[(r['arm'], r['endpoint'])].append(r)
    for (arm, endpoint), rr in sorted(groups.items()):
        valid = [r for r in rr if r['ratio'] is not None]
        grand.append({'arm': arm, 'endpoint': endpoint, 'areas_available': len(valid),
                      'areas_total': len(rr), 'area_equal_ratio': None if not valid else float(np.mean([r['ratio'] for r in valid])),
                      'ratio_range': None if not valid else [min(r['ratio'] for r in valid), max(r['ratio'] for r in valid)]})
    return {'per_quartet': out, 'per_area': per_area, 'area_equal': grand,
            'interpretation': 'Physical A/B grid sensitivity at fixed capture, not arbitrary heading invariance'}


def run(index_path: Path, out: Path):
    start = time.monotonic()
    if (out / 'results.json').exists():
        raise FileExistsError('Completed transfer analysis will not be replayed')
    bindings = {}
    cohort = json.loads(read_bound(COHORT, bindings, 2 * 1024**2))
    index = json.loads(read_bound(index_path, bindings, MAX_JSON))
    extraction_root = index_path.parent
    plan_path = extraction_root / 'plan.json'
    plan_sha = digest(read_bound(plan_path, bindings, 2 * 1024**2))
    completion = json.loads(read_bound(extraction_root / 'run_receipt.json', bindings, 2 * 1024**2))
    if completion.get('status') != 'complete' or completion.get('plan_sha256') != plan_sha:
        raise ValueError('Whole-cohort extraction completion receipt differs')
    if cohort.get('status') != 'frozen' or len(cohort['captures']) != 354 or len(cohort['quartets']) != 191:
        raise ValueError('Frozen cohort population differs')
    if len(index['units']) != 1416 or index.get('capture_count') != 354:
        raise ValueError('Extractor index population differs')
    subset_info, subset = old_content_subset(cohort, bindings)
    # The roster was saved before any new outcome read. Completion receipts and
    # code hashes are execution bindings, not revisions to that frozen selection.
    roster_sha = verify_frozen_roster(out / 'content_similar80_roster.json', subset_info, bindings)
    for source in (Path(__file__), PROTOCOL, Path(relation.__file__)):
        read_bound(source, bindings, 2 * 1024**2)
    desc, face_support, measured_bytes = load_descriptors(index, bindings)
    if len(desc) != 708:
        raise ValueError('Every retained capture/layout descriptor is required')
    save_descriptors(out, desc, face_support, bindings)
    rows, missing = quartet_rows(cohort, desc)
    summaries = summarize(rows, cohort, subset)
    phase = []
    for key in sorted({k for k, _ in desc}):
        a, b = desc[key, 'A'], desc[key, 'B']
        for endpoint in ALL_ENDPOINTS:
            if endpoint.startswith('relation_'):
                va, vb = a['columns'][endpoint[9:]], b['columns'][endpoint[9:]]
                displacement = None if va is None or vb is None else (va - vb)**2
            else:
                name = endpoint.removeprefix('unitnorm_').removeprefix('attention_')
                x, y = a['moments'][name], b['moments'][name]
                if endpoint.startswith('unitnorm_'):
                    xx, yy, xy = kernel(x, x), kernel(y, y), kernel(x, y)
                    displacement = None if min(xx, yy) <= 0 else safe_distance(1., 1., xy / math.sqrt(xx * yy))
                else:
                    displacement = safe_distance(kernel(x, x), kernel(y, y), kernel(x, y))
            phase.append({'capture_key': key, 'endpoint': endpoint, 'phase_distance_squared': displacement})
    grid = phase_grid_sensitivity(cohort, phase, rows)
    result = {'schema': 'ar_transfer_analysis/1', 'status': 'complete_fixed_analysis',
              'endpoints': {'primary': PRIMARY_ENDPOINTS, 'raw_companions': RAW_ATTENTION,
                            'unitnorm_companions': ATTENTION},
              'population': {'captures': len({k for k, _ in desc}), 'capture_layouts': len(desc),
                             'quartets': len(cohort['quartets']), 'areas': len({q['area_id'] for q in cohort['quartets']})},
              'content_similar80': subset_info, 'content_similar80_roster_sha256': roster_sha,
              'missing_quartets': missing,
              'analyses': summaries, 'same_capture_physical_layout': grid,
              'support': {'face_rows': face_support,
                          'layout_rows': [{'capture_key': k, 'layout': l, 'columns': v['support']}
                                          for (k, l), v in sorted(desc.items())]},
              'bindings': bindings,
              'resources': {'measured_output_bytes_read': measured_bytes,
                            'elapsed_seconds': time.monotonic() - start,
                            'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    save_new(out / 'results.json', result)
    print(json.dumps({'status': result['status'], 'population': result['population'],
                      'elapsed_seconds': result['resources']['elapsed_seconds']}))


def freeze_roster(index_path: Path, out: Path):
    """Bind the old-content selection before any new teacher outcome is read."""
    bindings = {}
    cohort = json.loads(read_bound(COHORT, bindings, 2 * 1024**2))
    index = json.loads(read_bound(index_path, bindings, MAX_JSON))
    if cohort.get('status') != 'frozen' or len(index.get('units', [])) != 1416:
        raise ValueError('Frozen population/index differs')
    subset_info, _ = old_content_subset(cohort, bindings)
    save_new(out / 'content_similar80_roster.json', {'schema': 'ar_transfer_content_roster/1',
             'source_bindings': bindings, 'subset': subset_info})
    print(json.dumps({'status': 'frozen_before_new_outcomes', 'subset_count': subset_info['count'],
                      'boundary_tied': subset_info['boundary_tied']}))


def pilot_descriptors(index_path: Path, out: Path):
    bindings = {}
    index = json.loads(read_bound(index_path, bindings, MAX_JSON))
    extraction_root = index_path.parent
    plan_sha = digest(read_bound(extraction_root / 'plan.json', bindings, 2 * 1024**2))
    completion = json.loads(read_bound(extraction_root / 'pilot_run_receipt.json', bindings, 2 * 1024**2))
    if completion.get('status') != 'complete' or completion.get('plan_sha256') != plan_sha:
        raise ValueError('Pilot extraction completion receipt differs')
    for source in (Path(__file__), PROTOCOL, Path(relation.__file__)):
        read_bound(source, bindings, 2 * 1024**2)
    byprovider = defaultdict(set)
    for u in index['units']:
        byprovider[u['provider']].add(u['capture_key'])
    if not {'apple', 'google'} <= set(byprovider):
        raise ValueError('Pilot providers absent')
    chosen = {min(byprovider['apple']), min(byprovider['google'])}
    units = [u for u in index['units'] if u['capture_key'] in chosen]
    if len(units) != 8:
        raise ValueError('Pilot needs two captures times four rings')
    desc, support, count = load_descriptors({'units': units}, bindings)
    if len(desc) != 4 or len(support) != 32:
        raise ValueError('Pilot compact descriptor support differs')
    save_descriptors(out / 'pilot', desc, support, bindings)
    print(json.dumps({'status': 'pilot_descriptors_ready', 'capture_keys': sorted(chosen),
                      'faces': len(support), 'measured_bytes_read': count}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('freeze-roster', 'pilot-descriptors', 'run'))
    ap.add_argument('--index', type=Path, default=ROOT / 'extractor/output_index.json')
    ap.add_argument('--out', type=Path, default=ROOT / 'analysis')
    args = ap.parse_args()
    if args.command == 'freeze-roster':
        freeze_roster(args.index, args.out)
    elif args.command == 'pilot-descriptors':
        pilot_descriptors(args.index, args.out)
    else:
        run(args.index, args.out)
