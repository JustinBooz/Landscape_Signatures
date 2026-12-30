#!/usr/bin/env python3
"""Outcome-blind reuse of named Step 9 panorama metadata for the frozen 72 anchors.

This stage makes no HTTP calls, reads no images or model outcomes, and never treats
an absent cached response as evidence of absent provider coverage.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pyproj import Transformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from apple_google_repeat_harvest import (  # noqa: E402
    APPLE_ARCHIVE_RAW, APPLE_ARCHIVE_RECEIPT, load_archived_apple_tiles,
    load_geo, parse_archived_apple, position_check, date_record,
)

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ALLOC = BASE / 'broadening_A_20261230/metadata_acquisition_allocation.json'
FRAME = BASE / 'panorama_repeat_expansion_20261229/fresh_geographic_seeds.json'
GOOGLE = BASE / 'panorama_repeat_expansion_20261229/google_fresh_r1/progress.json'
OTHER = BASE / 'broadening_A_20261230/other_source_matrix/retained.jsonl'
EXPOSED = BASE / 'panorama_repeat_expansion_20261229/prior_effect_exposed_captures.json'
OUT = BASE / 'step9_repeat_validation_20261230/discovery'
MAX_NAMED_READ = 128 << 20
MAX_OUTPUT = 20 << 20
RADIUS_M = 150.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def bound(path):
    p = Path(path)
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': digest(p)}


def put(name, obj):
    p = OUT / name
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if len(raw) > MAX_OUTPUT:
        raise RuntimeError(f'output limit exceeded: {name}: {len(raw)}')
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, p)
    return bound(p)


def date_interval(q):
    if not isinstance(q, dict) or not q.get('value'):
        return None
    value, precision = q['value'], q.get('precision')
    try:
        if precision == 'month':
            y, m = map(int, value.split('-'))
            start = dt.datetime(y, m, 1, tzinfo=dt.timezone.utc)
            end = dt.datetime(y + (m == 12), 1 if m == 12 else m + 1, 1,
                              tzinfo=dt.timezone.utc) - dt.timedelta(microseconds=1)
        elif precision == 'day':
            start = dt.datetime.combine(dt.date.fromisoformat(value), dt.time.min, dt.timezone.utc)
            end = start + dt.timedelta(days=1) - dt.timedelta(microseconds=1)
        elif precision == 'instant':
            start = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
            if start.tzinfo is None:
                start = start.replace(tzinfo=dt.timezone.utc)
            end = start
        else:
            return None
        return start, end
    except (ValueError, TypeError):
        return None


def pair(a, b):
    if a['key'] == b['key']:
        return None
    d = math.hypot(a['E'] - b['E'], a['N'] - b['N'])
    if d > 10:
        return None
    ia, ib = date_interval(a['capture_date']), date_interval(b['capture_date'])
    if ia is None or ib is None or a['capture_date']['value'] == b['capture_date']['value']:
        return None
    old, new = (ia, ib) if ia[0] <= ib[0] else (ib, ia)
    gap = (new[0] - old[1]).total_seconds() / 86400
    va, vb = a['capture_date']['value'], b['capture_date']['value']
    same_month = va[5:7] == vb[5:7]
    return {'a': a['key'], 'b': b['key'], 'distance_m': d,
            'conservative_min_gap_days': gap, 'same_calendar_month': same_month,
            'arm': 'primary_same_month_long_gap' if same_month and gap >= 365 else
                   ('other_month_long_gap' if gap >= 365 else 'short_or_uncertain_gap'),
            'sequence_relation': 'unknown',
            'prior_effect_exposed_count': int(a['prior_effect_exposed']) + int(b['prior_effect_exposed'])}


def derive_pairs(areas, observations):
    """Sparse <=10 m neighborhood join, never an all-pairs distance scan."""
    from scipy.spatial import cKDTree
    by_key = {q['key']: q for q in observations}
    all_pairs = []
    for area in areas:
        members = [by_key[k] for k in area['observation_keys'] if by_key[k]['panorama_verified']]
        found = []
        if len(members) > 1:
            tree = cKDTree([(q['E'], q['N']) for q in members])
            for i, j in sorted(tree.query_pairs(10.0)):
                a, b = members[i], members[j]
                p = pair(a, b)
                if p:
                    p['area_id'] = area['area_id']
                    if a['provider'] == b['provider'] and a.get('sequence_id') and b.get('sequence_id'):
                        p['sequence_relation'] = 'same' if a['sequence_id'] == b['sequence_id'] else 'distinct'
                    found.append(p)
        all_pairs.extend(found)
        area['pair_count_by_arm'] = dict(Counter(p['arm'] for p in found))
        area['distinct_sequence_status'] = ('observed_in_metadata' if any(p['sequence_relation'] == 'distinct' for p in found)
                                            else 'unverified')
    dedup = {(p['area_id'], *sorted((p['a'], p['b']))): p for p in all_pairs}
    return sorted(dedup.values(), key=lambda p: (p['area_id'], p['a'], p['b']))


def google_by_id_audit(cache):
    from streetlevel.streetview.parse import parse_coverage_tile_response
    from streetlevel.streetview.util import is_third_party_panoid
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    exact = {q['provider_id'] for q in cache['observations'] if q['provider'] == 'google' and q['exact_id_verified']}
    pending = {}
    by_area = defaultdict(set)
    for row in cache['anchors']:
        wire = row['google_coverage']['wire']
        if not wire:
            continue
        raw = Path(wire['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != wire['sha256'] or not raw.startswith(b")]}\'\n"):
            raise RuntimeError('saved Google coverage wire changed or has unknown format: ' + row['seed_id'])
        panos = parse_coverage_tile_response(json.loads(raw[5:]))
        ae, an = row['anchor_EN']
        for pano in panos:
            pid = str(pano.id)
            if not pid or is_third_party_panoid(pid):
                continue
            e, n = tr.transform(pano.lon, pano.lat)
            d = math.hypot(e-ae, n-an)
            if d > RADIUS_M:
                continue
            by_area[row['area_id']].add(pid)
            if pid in exact:
                continue
            item = pending.setdefault(pid, {'provider_id': pid, 'anchor_ids': [], 'area_ids': [],
                                            'nearest_anchor_distance_m': d,
                                            'listed_EN': [e, n], 'route': 'streetlevel.streetview.find_panorama_by_id(download_depth=False, locale=en)',
                                            'status': 'missing_exact_id_metadata', 'network_authorized_in_this_stage': False})
            item['anchor_ids'].append(row['seed_id'])
            item['area_ids'].append(row['area_id'])
            item['nearest_anchor_distance_m'] = min(item['nearest_anchor_distance_m'], d)
    for item in pending.values():
        item['anchor_ids'] = sorted(set(item['anchor_ids']))
        item['area_ids'] = sorted(set(item['area_ids']))
    ordered = sorted(pending.values(), key=lambda q: (q['nearest_anchor_distance_m'], q['provider_id']))
    return {'official_ids_within_150m_by_area': {k: len(v) for k, v in sorted(by_area.items())},
            'saved_exact_ids_near_frame': len(exact), 'missing_exact_id_count': len(ordered),
            'missing_exact_ids': ordered,
            'interpretation': '55 anchors have zero official IDs in saved coverage; 17 have one or more. Coverage tiles carry positions but no exact date/history. By-ID follow-up retains all returned years and rechecks actual coordinates.'}


def postprocess():
    cache = json.loads((OUT / 'cache_reuse.json').read_text())
    plan = json.loads((OUT / 'missing_query_plan.json').read_text())
    pairs = derive_pairs(cache['areas'], cache['observations'])
    cache['same_place_distinct_date_pairs_le_10m'] = pairs
    cache['counts']['pairs_by_arm'] = dict(Counter(p['arm'] for p in pairs))
    audit = google_by_id_audit(cache)
    cache['google_by_id_audit'] = {k: v for k, v in audit.items() if k != 'missing_exact_ids'}
    plan['google'].update(audit)
    cb = put('cache_reuse.json', cache)
    plan['cache_reuse_sha256'] = cb['sha256']
    pb = put('missing_query_plan.json', plan)
    print(json.dumps({'cache': cb, 'plan': pb, 'google_missing_exact_ids': audit['missing_exact_id_count'],
                      'pairs_by_arm': cache['counts']['pairs_by_arm']}))


def main():
    named = [ALLOC, FRAME, GOOGLE, OTHER, EXPOSED, APPLE_ARCHIVE_RECEIPT]
    sizes = {str(p): p.stat().st_size for p in named}
    if sum(sizes.values()) > MAX_NAMED_READ:
        raise RuntimeError('named source preflight exceeds 128 MiB: ' + str(sizes))
    allocation = json.loads(ALLOC.read_text())
    frame = json.loads(FRAME.read_text())
    if allocation['area_count'] != 24 or allocation['seed_count'] != 72 or allocation['type_count'] != 18:
        raise RuntimeError('allocation dimensions changed')
    if digest(FRAME) != allocation['source_sha256']:
        raise RuntimeError('allocation seed-frame binding changed')
    ids = [sid for a in allocation['areas'] for sid in a['seed_ids']]
    if len(ids) != 72 or len(set(ids)) != 72:
        raise RuntimeError('duplicate or missing allocated anchors')
    all_seeds = {s['seed_id']: s for s in frame['seeds']}
    seeds = [all_seeds[sid] for sid in ids]
    for a in allocation['areas']:
        for sid in a['seed_ids']:
            if all_seeds[sid]['area_id'] != a['area_id'] or int(all_seeds[sid]['stl_type']) != int(a['type']):
                raise RuntimeError('allocation area/type mismatch: ' + sid)
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    geo = load_geo()
    prior = set(json.loads(EXPOSED.read_text())['capture_keys'])
    progress = json.loads(GOOGLE.read_text())
    anchor_google = {r['seed_id']: r for r in progress['anchor_results'] if r['seed_id'] in set(ids)}
    if len(anchor_google) != 72:
        raise RuntimeError('saved Google anchor coverage is incomplete')
    google_obs = list(progress['observations'].values())
    other_obs = []
    with OTHER.open() as f:
        for line in f:
            other_obs.append(json.loads(line))
    apple_tiles = load_archived_apple_tiles(seeds)
    raw_apple_paths = [APPLE_ARCHIVE_RAW / r['raw_name'] for r in apple_tiles.values()]
    raw_bytes = sum(p.stat().st_size for p in raw_apple_paths)
    if sum(sizes.values()) + raw_bytes > MAX_NAMED_READ:
        raise RuntimeError('selected Apple raw tile preflight exceeds read cap')
    parsed_tiles = {key: parse_archived_apple(receipt) for key, receipt in apple_tiles.items()}
    from streetlevel.geo import wgs84_to_tile_coord
    per_anchor = []
    all_observations = {}
    source_wires = {}
    provider_hits = Counter()
    for seed in seeds:
        sid, typ = seed['seed_id'], int(seed['stl_type'])
        target = (float(seed['E']), float(seed['N']))
        google = anchor_google[sid]
        gwire = google.get('coverage_wire')
        if gwire and str(gwire['path']) not in source_wires:
            if digest(gwire['path']) != gwire['sha256']:
                raise RuntimeError('Google coverage wire changed for ' + sid)
            source_wires[str(gwire['path'])] = gwire
        tile_key = tuple(map(int, wgs84_to_tile_coord(float(seed['lat']), float(seed['lon']), 17)))
        tile_data = parsed_tiles.get(tile_key)
        availability = {'google': 'saved_coverage_complete',
                        'apple': 'saved_exact_z17_tile' if tile_data else 'missing_exact_tile',
                        'bing': 'no_saved_anchor_coverage', 'mapillary': 'no_saved_anchor_coverage',
                        'panoramax': 'no_saved_anchor_coverage'}
        keys = []
        def add(rec):
            if rec['distance_to_anchor_m'] > RADIUS_M:
                return
            key = rec['key']
            if key in all_observations:
                old = all_observations[key]
                if math.hypot(old['E'] - rec['E'], old['N'] - rec['N']) > .1 or old['capture_date'] != rec['capture_date']:
                    raise RuntimeError('conflicting saved observation: ' + key)
                old['anchor_ids'].append(sid)
            else:
                rec['anchor_ids'] = [sid]
                all_observations[key] = rec
            keys.append(key)
            provider_hits[rec['provider']] += 1
        for q in google_obs:
            if int(q['stl_type']) != typ:
                continue
            d = math.hypot(float(q['E']) - target[0], float(q['N']) - target[1])
            if d > RADIUS_M:
                continue
            check = position_check(q['lon'], q['lat'], typ, tr, *geo[:4])
            if not check['eligible_position'] or not q.get('exact_id_verified'):
                continue
            sizes_google = q.get('image_sizes') or []
            pano = bool(sizes_google and any(z['width'] == 2 * z['height'] for z in sizes_google))
            wire = q.get('detail_wire')
            if wire and str(wire['path']) not in source_wires:
                if digest(wire['path']) != wire['sha256']:
                    raise RuntimeError('Google detail wire changed: ' + str(wire['path']))
                source_wires[str(wire['path'])] = wire
            add({'key': 'google:' + str(q['id']), 'provider': 'google', 'provider_id': str(q['id']),
                 'E': check['E'], 'N': check['N'], 'lat': float(q['lat']), 'lon': float(q['lon']),
                 'stl_type': typ, 'distance_to_anchor_m': d,
                 'capture_date': q['capture_date'], 'panorama_verified': pano,
                 'panorama_evidence': 'exact_id_2to1_image_sizes' if pano else 'unverified_image_shape',
                 'position_checks': check, 'exact_id_verified': True,
                 'provider_source': q.get('provider_source'), 'sequence_id': None,
                 'campaign_id': None, 'campaign_evidence': 'unknown',
                 'prior_effect_exposed': 'google:' + str(q['id']) in prior,
                 'source_wire': wire, 'source_record': str(GOOGLE)})
        if tile_data:
            tile, wire = tile_data
            source_wires[wire['path']] = wire
            for p in tile.panos:
                e, n = tr.transform(float(p.lon), float(p.lat))
                d = math.hypot(e - target[0], n - target[1])
                if d > RADIUS_M:
                    continue
                check = position_check(p.lon, p.lat, typ, tr, *geo[:4])
                if not check['eligible_position']:
                    continue
                pid = str(p.id) + '_' + str(p.build_id)
                add({'key': 'apple:' + pid, 'provider': 'apple', 'provider_id': pid,
                     'E': check['E'], 'N': check['N'], 'lat': float(p.lat), 'lon': float(p.lon),
                     'stl_type': typ, 'distance_to_anchor_m': d,
                     'capture_date': date_record(p.date), 'panorama_verified': True,
                     'panorama_evidence': 'Apple_Look_Around_coverage_tile_panorama_record',
                     'position_checks': check, 'exact_id_verified': True,
                     'coverage_type': getattr(getattr(p, 'coverage_type', None), 'name', None),
                     'build_id': str(p.build_id), 'sequence_id': None,
                     'campaign_id': None, 'campaign_evidence': 'unknown_build_id_not_campaign',
                     'prior_effect_exposed': 'apple:' + pid in prior,
                     'source_wire': wire, 'source_record': str(APPLE_ARCHIVE_RECEIPT)})
        # Retained rows are eligible metadata, but the historical search did not cover this
        # FRESH anchor. A nearby row is an observation, never a complete coverage result.
        for q in other_obs:
            if typ not in q.get('actual_stl_types', []):
                continue
            d = math.hypot(float(q['E']) - target[0], float(q['N']) - target[1])
            if d > RADIUS_M:
                continue
            check = position_check(float(q['E']), float(q['N']), typ,
                                   Transformer.from_crs(2056, 2056, always_xy=True), *geo[:4])
            # position_check takes lon/lat; identity transform above makes E/N valid inputs.
            if not check['eligible_position']:
                continue
            provider = q['provider']
            captured = q.get('captured_at')
            precision = 'instant' if captured and 'T' in captured else ('day' if captured and len(captured) == 10 else 'missing')
            key = provider + ':' + str(q['provider_id'])
            add({'key': key, 'provider': provider, 'provider_id': str(q['provider_id']),
                 'E': check['E'], 'N': check['N'], 'lat': None, 'lon': None,
                 'stl_type': typ, 'distance_to_anchor_m': d,
                 'capture_date': {'value': captured, 'precision': precision},
                 'panorama_verified': q.get('is_pano') is True,
                 'panorama_evidence': 'retained_source_is_pano_true' if q.get('is_pano') is True else 'unverified',
                 'position_checks': check, 'exact_id_verified': False,
                 'sequence_id': q.get('sequence_id'), 'campaign_id': None,
                 'campaign_evidence': 'source_sequence_only' if q.get('sequence_id') else 'unknown',
                 'prior_effect_exposed': key in prior, 'source_record': str(OTHER),
                 'source_lines': q.get('source_lines')})
        per_anchor.append({'seed_id': sid, 'area_id': seed['area_id'], 'stl_type': typ,
                           'anchor_EN': list(target), 'availability': availability,
                           'google_coverage': {'official_within150m': google.get('official_within150m', 0),
                                               'current_id': google.get('current_id'),
                                               'status': google['status'], 'wire': gwire},
                           'apple_archived_tile': tile_data[1] if tile_data else None,
                           'observation_keys': sorted(set(keys))})
    areas = []
    for area in allocation['areas']:
        ak = set(k for row in per_anchor if row['area_id'] == area['area_id'] for k in row['observation_keys'])
        members = [all_observations[k] for k in sorted(ak) if all_observations[k]['panorama_verified']]
        areas.append({'area_id': area['area_id'], 'stl_type': area['type'],
                      'cell_5km': area['cell_5km'], 'cell_20km': area['cell_20km'],
                      'anchor_ids': area['seed_ids'], 'observation_keys': sorted(ak),
                      'pair_count_by_arm': {},
                      'provider_observations': dict(Counter(q['provider'] for q in members)),
                      'distinct_sequence_status': 'unverified',
                      'two_place_100_500m_status': 'unassessed_until_pair_assignment'})
    all_pairs = derive_pairs(areas, list(all_observations.values()))
    missing = []
    routes = {
        'apple': 'streetlevel.lookaround.get_coverage_tile_by_latlon at z17; parse all returned dates; archive exact tile first',
        'bing': 'streetlevel.streetside.api.build_find_panoramas_request_url 150m bbox; parse_panoramas; subdivide capped 50-row boxes with measured requests',
        'mapillary': 'Mapillary public z14 vector coverage tile route in other_panorama_sources.mapillary; decode panorama flag, capture time and sequence; reuse identical tile key before HTTP',
        'panoramax': 'Panoramax API /api/search bbox, limit=500, follow bounded next links; require interior_orientation field_of_view=360 or later exact representation proof',
    }
    for row in per_anchor:
        for provider in ('apple', 'bing', 'mapillary', 'panoramax'):
            if provider == 'apple' and row['availability']['apple'] == 'saved_exact_z17_tile':
                continue
            missing.append({'seed_id': row['seed_id'], 'area_id': row['area_id'],
                            'provider': provider, 'anchor_EN': row['anchor_EN'],
                            'route': routes[provider], 'status': 'missing_saved_anchor_coverage',
                            'network_authorized_in_this_stage': False})
    cache = {'schema': 'step9_repeat_discovery_cache_v1', 'scope': '72-anchor outcome-blind metadata reuse only',
             'allocation': bound(ALLOC), 'frame': bound(FRAME), 'source_bindings': [bound(p) for p in named] + [bound(p) for p in raw_apple_paths],
             'source_wires_verified_count': len(source_wires), 'source_wires': sorted(source_wires.values(), key=lambda x: x['path']),
             'areas': areas, 'anchors': per_anchor,
             'observations': sorted(all_observations.values(), key=lambda r: r['key']),
             'same_place_distinct_date_pairs_le_10m': all_pairs,
             'counts': {'areas': len(areas), 'anchors': len(per_anchor),
                        'saved_google_coverage': len(per_anchor),
                        'saved_apple_exact_tiles': sum(r['apple_archived_tile'] is not None for r in per_anchor),
                        'observations_by_provider_with_anchor_overlap': dict(provider_hits),
                        'unique_observations': len(all_observations),
                        'pairs_by_arm': dict(Counter(p['arm'] for p in all_pairs))},
             'limitations': ['No image/pixel QC or frozen-model outcome read.',
                             'Saved Google coverage is time-specific; absent current ID is not proof of no historical imagery.',
                             'Apple build ID is not a campaign ID.',
                             'Other-provider retained nearby observations do not establish complete anchor coverage.',
                             'Sequence/campaign independence and two-place assignment remain unresolved.']}
    plan = {'schema': 'step9_repeat_missing_query_plan_v1', 'allocation': bound(ALLOC),
            'cache_reuse_path': str(OUT / 'cache_reuse.json'),
            'missing_anchor_provider_lookups': missing,
            'lookup_count_by_provider': dict(Counter(x['provider'] for x in missing)),
            'logical_lookup_count': len(missing),
            'http_request_count': 'unmeasured; pagination, Bing subdivisions, tile sharing, and exact-ID detail can change it',
            'google': {'saved_coverage_anchors': 72, 'initial_coverage_missing': 0,
                       'detail_followup': 'Only after target pair eligibility and existing by-ID cache audit; use working get_coverage_tile_by_latlon/find_panorama_by_id route, never GeoPhotoService.SingleImageSearch.'},
            'required_after_query': ['Save raw responses and exact request ledger; preserve partial/failure statuses.',
                                     'Verify every actual camera coordinate against STL/training/protected/human-site geometry.',
                                     'Retain native date precision, true panorama evidence, and sequence/campaign provenance.',
                                     'Recompute <=10m distinct-date pairs and 100-500m primary / 500-2000m sensitivity two-place groups.',
                                     'Check exposure and imagery availability before any independent validation claim.'],
            'network_requests_executed': 0, 'image_downloads_executed': 0}
    cache['google_by_id_audit'] = {k: v for k, v in google_by_id_audit(cache).items() if k != 'missing_exact_ids'}
    audit = google_by_id_audit(cache)
    plan['google'].update(audit)
    cache_binding = put('cache_reuse.json', cache)
    plan['cache_reuse_sha256'] = cache_binding['sha256']
    plan_binding = put('missing_query_plan.json', plan)
    print(json.dumps({'cache': cache_binding, 'plan': plan_binding, 'counts': cache['counts'],
                      'missing_lookups': plan['lookup_count_by_provider'],
                      'named_source_preflight_bytes': sum(sizes.values()) + raw_bytes}))


if __name__ == '__main__':
    if '--postprocess' in sys.argv:
        postprocess()
    else:
        main()
